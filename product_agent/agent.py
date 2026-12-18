"""Assemble the Product Catalog Research Agent using langchain.agents.create_agent."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver

from product_agent.catalog_boundary import CatalogGateway
from product_agent.llm import create_chat_model
from product_agent.middleware import CatalogAgentMiddleware
from product_agent.prompts import SYSTEM_PROMPT
from product_agent.search import Embedder, HybridSearchEngine, ScoringConfig
from product_agent.state import AgentState
from product_agent.tools import build_tools


def build_agent(
    *,
    model: BaseChatModel | None = None,
    embedder: Embedder | None = None,
    scoring_config: ScoringConfig | None = None,
    checkpointer=None,
    middleware: CatalogAgentMiddleware | None = None,
):
    """Build and compile the LangChain v1 catalog research agent."""
    gateway = CatalogGateway()
    search_engine = HybridSearchEngine(gateway, embedder=embedder, config=scoring_config)
    tools = build_tools(gateway, search_engine)

    chat_model = model or create_chat_model()
    mw = middleware or CatalogAgentMiddleware()
    saver = checkpointer if checkpointer is not None else MemorySaver()

    agent = create_agent(
        model=chat_model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        state_schema=AgentState,
        middleware=[mw],
        checkpointer=saver,
    )
    return agent, mw, gateway, search_engine
