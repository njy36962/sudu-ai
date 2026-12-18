"""Interactive async CLI for chatting with the Product Catalog Research Agent."""

from __future__ import annotations

import asyncio
import uuid

from product_agent.agent import build_agent


def extract_text(content) -> str:
    """Extract readable text from either str or LangChain content-block lists."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if parts:
            return "\n".join(parts)
    return str(content)


async def run_cli() -> None:
    print("Initializing Product Catalog Research Agent (loading local embeddings)...")
    agent, mw, _, _ = build_agent()
    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}
    print("Ready. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
        )
        reply = extract_text(result["messages"][-1].content)
        print(f"\nAgent: {reply}\n")


if __name__ == "__main__":
    asyncio.run(run_cli())
