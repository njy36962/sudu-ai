"""Run the 3 required live agent demo scenarios and save verbatim transcripts."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli import extract_text
from product_agent.agent import build_agent

DEMOS_DIR = Path(__file__).resolve().parent.parent / "demos"


async def run_scenario(
    filename: str,
    title: str,
    turns: list[str],
    thread_id: str,
) -> None:
    agent, mw, _, _ = build_agent()
    cfg = {"configurable": {"thread_id": thread_id}}
    lines = [f"# {title}\n"]
    seen_msgs = 0

    for user_text in turns:
        lines.append(f"**User:** {user_text}\n")
        res = await agent.ainvoke(
            {"messages": [{"role": "user", "content": user_text}]},
            config=cfg,
        )
        new_msgs = res["messages"][seen_msgs:]
        seen_msgs = len(res["messages"])

        tool_trace = []
        for m in new_msgs:
            if m.type == "ai" and getattr(m, "tool_calls", None):
                for tc in m.tool_calls:
                    tool_trace.append(f"{tc['name']}({tc['args']})")
        if tool_trace:
            lines.append(f"*Tools called:* `{' -> '.join(tool_trace)}`\n")

        reply = extract_text(res["messages"][-1].content)
        lines.append(f"**Agent:**\n{reply}\n")
        lines.append("---\n")

    lines.append(
        f"*Telemetry:* {len(mw.call_log)} model call(s) wrapped by `CatalogAgentMiddleware`.\n"
    )
    out_path = DEMOS_DIR / filename
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out_path} ({len(mw.call_log)} model calls)")


async def main() -> None:
    DEMOS_DIR.mkdir(parents=True, exist_ok=True)

    await run_scenario(
        "01_ambiguous_search.md",
        "Demo 1: Ambiguous Search -> Clarification -> Selection",
        [
            "cable gland pg16",
            "the brass one",
        ],
        thread_id="demo-1",
    )

    await run_scenario(
        "02_state_across_turns.md",
        "Demo 2: Multi-Turn State & Shortlist Quantity Merging",
        [
            "add 5 of P-0001 and 3 of P-0004",
            "add 2 more of P-0001",
            "show my shortlist",
        ],
        thread_id="demo-2",
    )

    await run_scenario(
        "03_error_handling.md",
        "Demo 3: Graceful Error Handling",
        [
            "add -2 of P-0001 to my shortlist",
            "get details for product P-9999",
        ],
        thread_id="demo-3",
    )


if __name__ == "__main__":
    asyncio.run(main())
