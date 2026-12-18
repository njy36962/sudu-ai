"""Model-wrapping middleware for observability, state hints, and 429 retry."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import SystemMessage

logger = logging.getLogger(__name__)


@dataclass
class ModelCallRecord:
    """Telemetry recorded per LLM call."""

    call_index: int
    elapsed_ms: float
    message_count: int
    tool_calls: list[str]


def _inject_state_hint(request: ModelRequest) -> ModelRequest:
    """Append a lightweight runtime hint about selected_product and shortlist."""
    state = getattr(request, "state", None) or {}
    selected = state.get("selected_product")
    shortlist = state.get("shortlist") or []

    hints: list[str] = []
    if isinstance(selected, dict) and selected.get("id"):
        hints.append(f"Current selected_product: {selected['id']} ({selected.get('name', '')})")
    if shortlist:
        total_qty = sum(int(i.get("quantity", 0)) for i in shortlist)
        hints.append(f"Current shortlist: {len(shortlist)} distinct item(s), {total_qty} total unit(s)")

    if not hints:
        return request

    hint_line = "\n\n[Runtime State]\n" + "\n".join(f"- {h}" for h in hints)
    current_prompt = request.system_prompt or ""
    return request.override(system_prompt=(current_prompt + hint_line).strip())


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "rate_limit" in msg


class CatalogAgentMiddleware(AgentMiddleware):
    """Wraps both sync and async model calls with telemetry, state context, and 429 retry."""

    def __init__(self, max_retries: int = 2) -> None:
        super().__init__()
        self.max_retries = max_retries
        self.call_log: list[ModelCallRecord] = []

    def _record(self, request: ModelRequest, response: ModelResponse, start: float) -> None:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        tool_names: list[str] = []
        for msg in getattr(response, "result", []) or []:
            for tc in getattr(msg, "tool_calls", []) or []:
                tool_names.append(str(tc.get("name", "")))
        rec = ModelCallRecord(
            call_index=len(self.call_log) + 1,
            elapsed_ms=elapsed_ms,
            message_count=len(request.messages),
            tool_calls=tool_names,
        )
        self.call_log.append(rec)
        logger.info("model_call #%d elapsed_ms=%.2f tools=%s", rec.call_index, rec.elapsed_ms, rec.tool_calls)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        enriched = _inject_state_hint(request)
        start = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = handler(enriched)
                self._record(enriched, response, start)
                return response
            except Exception as exc:
                last_exc = exc
                if not _is_rate_limit_error(exc) or attempt >= self.max_retries:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise last_exc  # pragma: no cover

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        enriched = _inject_state_hint(request)
        start = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await handler(enriched)
                self._record(enriched, response, start)
                return response
            except Exception as exc:
                last_exc = exc
                if not _is_rate_limit_error(exc) or attempt >= self.max_retries:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))
        raise last_exc  # pragma: no cover
