"""Hybrid search engine combining local semantic embeddings and keyword matching."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from product_agent.catalog_boundary import (
    CatalogGateway,
    Product,
    compact_alnum,
    normalize_code,
    normalize_text,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _norm_tokens(text: str) -> set[str]:
    """Tokenize normalized text and fold trailing `.0` (e.g. `6.0` -> `6`)."""
    tokens: set[str] = set()
    for tok in _TOKEN_RE.findall(normalize_text(text)):
        tokens.add(tok)
        if tok.endswith(".0"):
            tokens.add(tok[:-2])
    return tokens


class Embedder(Protocol):
    """Minimal embedding interface so tests can swap in deterministic fakes."""

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """Local ONNX embedder backed by FastEmbed (BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.asarray(next(self._model.query_embed(text)), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


@dataclass(frozen=True)
class ScoringConfig:
    """Tunable parameters for hybrid scoring and auto-select thresholding."""

    semantic_weight: float = 0.55
    keyword_weight: float = 0.45
    exact_code_bonus: float = 0.35
    exact_name_bonus: float = 0.20
    dual_match_bonus: float = 0.15
    semantic_floor: float = 0.52
    min_result_score: float = 0.25
    confidence_threshold: float = 0.78
    margin_threshold: float = 0.08


@dataclass(frozen=True)
class ScoredProduct:
    """A single ranked catalog candidate with score breakdown."""

    product: Product
    confidence: float
    raw_score: float
    semantic_score: float
    keyword_score: float
    exact_match: bool
    dual_match: bool


@dataclass(frozen=True)
class SearchResult:
    """Structured outcome returned by `HybridSearchEngine.search_async`."""

    status: str  # "auto_selected" | "needs_clarification" | "no_results"
    query: str
    selected: ScoredProduct | None
    candidates: list[ScoredProduct]
    question: str | None = None
    message: str | None = None


def compute_keyword_score(query: str, product: Product, *, in_service_hits: bool) -> tuple[float, str | None]:
    """Return (keyword_score in [0, 1], exact_kind: 'code' | 'name' | None)."""
    q_norm = normalize_text(query)
    if not q_norm:
        return 0.0, None

    q_compact = compact_alnum(query)
    code_compact = compact_alnum(product.code)
    name_norm = normalize_text(product.name)
    name_compact = compact_alnum(product.name)

    exact_kind: str | None = None
    if q_norm == product.code_clean or (q_compact and q_compact == code_compact):
        exact_kind = "code"
    elif q_norm == name_norm or (q_compact and q_compact == name_compact):
        exact_kind = "name"

    q_tokens = _norm_tokens(query)
    # Also add compact version for multi-part tokens like `6mm` vs `6` + `mm`
    target_tokens = _norm_tokens(f"{product.name} {product.code}")
    desc_tokens = _norm_tokens(product.description)

    if not q_tokens:
        return 0.0, exact_kind

    name_code_overlap = len(q_tokens & target_tokens) / len(q_tokens)
    all_overlap = len(q_tokens & (target_tokens | desc_tokens)) / len(q_tokens)

    score = 0.65 * name_code_overlap + 0.25 * all_overlap
    if q_norm in name_norm or q_norm in product.code_clean:
        score += 0.25
    elif q_compact and (q_compact in name_compact or q_compact in code_compact):
        score += 0.20

    if in_service_hits and score == 0.0:
        score = 0.15

    return min(1.0, score), exact_kind


class HybridSearchEngine:
    """Combines semantic embeddings and normalized keyword matching."""

    def __init__(
        self,
        gateway: CatalogGateway,
        embedder: Embedder | None = None,
        config: ScoringConfig | None = None,
    ) -> None:
        self.gateway = gateway
        self.embedder = embedder or FastEmbedder()
        self.config = config or ScoringConfig()
        self._products = gateway.all_products()
        self._doc_texts = [
            f"{p.name} | {p.code} | {p.category} | {p.description[:400]}"
            for p in self._products
        ]
        self._doc_matrix = self.embedder.embed_documents(self._doc_texts)

    async def search_async(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 5,
    ) -> SearchResult:
        """Run semantic embedding + CatalogService keyword lookup concurrently."""
        clean_query = query.strip()
        if not clean_query:
            return SearchResult(
                status="no_results",
                query=query,
                selected=None,
                candidates=[],
                message=(
                    "Please enter a product name, SKU code, or description. "
                    f"Available categories: {', '.join(self.gateway.list_categories())}."
                ),
            )

        # Genuinely async: run CPU embedding off the event loop concurrently with CatalogService
        q_vec, kw_hits = await asyncio.gather(
            asyncio.to_thread(self.embedder.embed_query, clean_query),
            self.gateway.search_keyword_async(clean_query, category=category),
        )
        kw_hit_ids = {p.id for p in kw_hits}

        raw_sims = self._doc_matrix @ q_vec
        cfg = self.config
        cat_norm = normalize_text(category) if category else None

        scored: list[ScoredProduct] = []
        for idx, product in enumerate(self._products):
            if cat_norm and normalize_text(product.category) != cat_norm:
                continue

            sem_score = float(max(0.0, min(1.0, raw_sims[idx])))
            kw_score, exact_kind = compute_keyword_score(
                clean_query, product, in_service_hits=(product.id in kw_hit_ids)
            )

            base = cfg.semantic_weight * sem_score + cfg.keyword_weight * kw_score
            exact_bonus = 0.0
            if exact_kind == "code":
                exact_bonus = cfg.exact_code_bonus
            elif exact_kind == "name":
                exact_bonus = cfg.exact_name_bonus

            dual = sem_score >= cfg.semantic_floor and kw_score > 0.0
            dual_bonus = cfg.dual_match_bonus if dual else 0.0

            raw_score = base + exact_bonus + dual_bonus
            confidence = round(min(1.0, raw_score), 4)

            if confidence >= cfg.min_result_score:
                scored.append(
                    ScoredProduct(
                        product=product,
                        confidence=confidence,
                        raw_score=round(raw_score, 4),
                        semantic_score=round(sem_score, 4),
                        keyword_score=round(kw_score, 4),
                        exact_match=(exact_kind is not None),
                        dual_match=dual,
                    )
                )

        scored.sort(key=lambda s: (-s.raw_score, -s.keyword_score, s.product.id))
        top_candidates = scored[:limit]

        if not top_candidates:
            cats = ", ".join(self.gateway.list_categories()[:5])
            return SearchResult(
                status="no_results",
                query=clean_query,
                selected=None,
                candidates=[],
                message=(
                    f"No products matched '{clean_query}'. Try broader keywords, a SKU code, "
                    f"or browse categories like {cats}."
                ),
            )

        top1 = top_candidates[0]
        margin = (
            top1.raw_score - top_candidates[1].raw_score
            if len(top_candidates) > 1
            else top1.raw_score
        )
        if top1.confidence >= cfg.confidence_threshold and margin >= cfg.margin_threshold:
            return SearchResult(
                status="auto_selected",
                query=clean_query,
                selected=top1,
                candidates=top_candidates,
            )

        lines = [
            f"{i}. {c.product.name} ({c.product.code}, ID: {c.product.id})"
            for i, c in enumerate(top_candidates, 1)
        ]
        question = (
            f"Multiple products matched '{clean_query}'. Please pick one by number or ID:\n"
            + "\n".join(lines)
        )
        return SearchResult(
            status="needs_clarification",
            query=clean_query,
            selected=None,
            candidates=top_candidates,
            question=question,
        )
