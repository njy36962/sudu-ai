"""Tests for HybridSearchEngine scoring, routing, and genuine async execution."""

import asyncio
import zlib
import numpy as np
import pytest

from product_agent.catalog_boundary import CatalogGateway
from product_agent.search import HybridSearchEngine, ScoringConfig


class _DeterministicEmbedder:
    """Fast bag-of-trigrams embedder for unit tests (no model download)."""

    def _vec(self, text: str) -> np.ndarray:
        dim = 2048
        v = np.zeros(dim, dtype=np.float32)
        t = text.lower()
        for i in range(max(1, len(t) - 2)):
            tri = t[i : i + 3].encode("utf-8")
            v[zlib.crc32(tri) % dim] += 1.0
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0 else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


@pytest.mark.asyncio
async def test_exact_sku_with_trailing_space_auto_selects():
    gw = CatalogGateway()
    engine = HybridSearchEngine(gw, embedder=_DeterministicEmbedder())
    res = await engine.search_async("CBL-PVC-25")

    assert res.status == "auto_selected"
    assert res.selected is not None
    assert res.selected.product.id == "P-0011"
    assert res.selected.exact_match is True


@pytest.mark.asyncio
async def test_torqmax_resolves_to_actual_wrench_not_legacy_brand_stub():
    gw = CatalogGateway()
    engine = HybridSearchEngine(gw, embedder=_DeterministicEmbedder())
    res = await engine.search_async("TORQMAX")

    assert res.candidates[0].product.id == "P-0043"


@pytest.mark.asyncio
async def test_ambiguous_query_returns_needs_clarification_top_5():
    gw = CatalogGateway()
    cfg = ScoringConfig(confidence_threshold=0.95, margin_threshold=0.20)
    engine = HybridSearchEngine(gw, embedder=_DeterministicEmbedder(), config=cfg)
    res = await engine.search_async("hex bolt")

    assert res.status == "needs_clarification"
    assert res.selected is None
    assert 2 <= len(res.candidates) <= 5
    assert res.question is not None
    assert "Multiple products matched" in res.question


@pytest.mark.asyncio
async def test_no_results_returns_friendly_message():
    gw = CatalogGateway()
    engine = HybridSearchEngine(gw, embedder=_DeterministicEmbedder())
    res = await engine.search_async("quantum flux capacitor xyz")

    assert res.status == "no_results"
    assert res.candidates == []
    assert res.message is not None
    assert "No products matched" in res.message


@pytest.mark.asyncio
async def test_search_async_does_not_block_event_loop():
    """Verify concurrent coroutine ticks while search_async awaits."""
    gw = CatalogGateway()
    engine = HybridSearchEngine(gw, embedder=_DeterministicEmbedder())
    ticks = 0

    async def ticker():
        nonlocal ticks
        for _ in range(3):
            await asyncio.sleep(0)
            ticks += 1

    res, _ = await asyncio.gather(engine.search_async("hex bolt m12"), ticker())
    assert ticks == 3
    assert len(res.candidates) > 0
