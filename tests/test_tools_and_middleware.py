"""Behavior tests for the 4 tools, CatalogAgentMiddleware, and create_agent graph."""

from __future__ import annotations

import json
from typing import Any, List, Optional

import numpy as np
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command

from product_agent.agent import build_agent
from product_agent.catalog_boundary import CatalogGateway
from product_agent.formatting import MAX_TOOL_CHARS
from product_agent.search import HybridSearchEngine
from product_agent.tools import build_tools


class _DummyEmbedder:
    def _vec(self, text: str) -> np.ndarray:
        dim = 64
        v = np.zeros(dim, dtype=np.float32)
        for i in range(max(1, len(text) - 2)):
            v[hash(text[i : i + 3].lower()) % dim] += 1.0
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class _ScriptedChatModel(BaseChatModel):
    """Minimal deterministic chat model supporting bind_tools and scripted responses."""

    responses: List[AIMessage]
    idx: int = 0
    seen_system_prompts: List[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-test"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if messages and messages[0].type == "system":
            self.seen_system_prompts.append(str(messages[0].content))
        msg = self.responses[self.idx]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.asyncio
async def test_tools_direct_contracts_and_error_handling():
    gw = CatalogGateway()
    engine = HybridSearchEngine(gw, embedder=_DummyEmbedder())
    search_products, get_product_details, add_to_shortlist, get_shortlist = build_tools(gw, engine)

    # 1. search_products auto-select returns Command updating selected_product
    cmd = await search_products.ainvoke(
        {"type": "tool_call", "name": "search_products", "args": {"query": "FST-HB-M12X50"}, "id": "tc-1"}
    )
    assert isinstance(cmd, Command)
    assert cmd.update["selected_product"]["id"] == "P-0001"
    assert len(cmd.update["messages"][0].content) <= MAX_TOOL_CHARS

    # 2. get_product_details handles ProductNotFound gracefully & P-0061 <= 2,000 chars
    err_msg = get_product_details.invoke(
        {"type": "tool_call", "name": "get_product_details", "args": {"product_id": "P-9999"}, "id": "tc-2"}
    )
    err = json.loads(err_msg.content)
    assert err["status"] == "error"
    assert err["error"] == "product_not_found"

    p61_cmd = get_product_details.invoke(
        {"type": "tool_call", "name": "get_product_details", "args": {"product_id": "P-0061"}, "id": "tc-3"}
    )
    assert isinstance(p61_cmd, Command)
    assert len(p61_cmd.update["messages"][0].content) <= MAX_TOOL_CHARS

    # 3. add_to_shortlist rejects invalid quantity and nonexistent product gracefully
    bad_qty_msg = add_to_shortlist.invoke(
        {"type": "tool_call", "name": "add_to_shortlist", "args": {"product_id": "P-0001", "quantity": 0}, "id": "tc-4"}
    )
    bad_qty = json.loads(bad_qty_msg.content)
    assert bad_qty["status"] == "error"
    assert bad_qty["error"] == "invalid_quantity"

    bad_id_msg = add_to_shortlist.invoke(
        {"type": "tool_call", "name": "add_to_shortlist", "args": {"product_id": "P-9999", "quantity": 2}, "id": "tc-5"}
    )
    bad_id = json.loads(bad_id_msg.content)
    assert bad_id["status"] == "error"
    assert bad_id["error"] == "product_not_found"

    # 4. get_shortlist reads InjectedState without touching CatalogGateway
    gw.get_product = lambda _: (_ for _ in ()).throw(AssertionError("Should not touch catalog!"))
    summary = get_shortlist.invoke(
        {"shortlist": [{"id": "P-0001", "code": "FST-HB-M12X50", "name": "Hex Bolt", "price": 1.85, "currency": "MYR", "uom": "PCS", "quantity": 4}]}
    )
    assert summary["subtotal"] == 7.4
    assert summary["total_quantity"] == 4


@pytest.mark.asyncio
async def test_create_agent_end_to_end_with_middleware_and_batch_shortlist():
    scripted = _ScriptedChatModel(
        responses=[
            # Turn 1: batch add 5 of P-0001 and 3 of P-0004
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "add_to_shortlist",
                        "args": {
                            "items": [
                                {"product_id": "P-0001", "quantity": 5},
                                {"product_id": "P-0004", "quantity": 3},
                            ]
                        },
                        "id": "call-1",
                    }
                ],
            ),
            AIMessage(content="Added 5 of P-0001 and 3 of P-0004 to your shortlist."),
            # Turn 2: add 2 more of P-0001, then read shortlist
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "add_to_shortlist",
                        "args": {"product_id": "P-0001", "quantity": 2},
                        "id": "call-2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "get_shortlist", "args": {}, "id": "call-3"}],
            ),
            AIMessage(content="Your shortlist now has 7 of P-0001 and 3 of P-0004."),
        ]
    )

    agent, mw, _, _ = build_agent(model=scripted, embedder=_DummyEmbedder())
    cfg = {"configurable": {"thread_id": "test-thread-1"}}

    r1 = await agent.ainvoke({"messages": [{"role": "user", "content": "Add 5 of P-0001 and 3 of P-0004"}]}, config=cfg)
    assert len(r1["shortlist"]) == 2

    r2 = await agent.ainvoke({"messages": [{"role": "user", "content": "Add 2 more P-0001 and show shortlist"}]}, config=cfg)
    by_id = {item["id"]: item for item in r2["shortlist"]}
    assert by_id["P-0001"]["quantity"] == 7  # 5 + 2 merged by reducer!
    assert by_id["P-0004"]["quantity"] == 3

    # Middleware wrapped every async model call and injected [Runtime State] on later calls
    assert len(mw.call_log) == 5
    assert any("[Runtime State]" in p for p in scripted.seen_system_prompts)

    # Every tool message in state must stay <= 2,000 chars
    for msg in r2["messages"]:
        if msg.type == "tool":
            assert len(str(msg.content)) <= MAX_TOOL_CHARS
