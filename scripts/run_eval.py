"""Evaluate HybridSearchEngine against eval/queries.json (Section 5).

Reports top-1 accuracy and exact failing query names for:
1. Reference baseline: CatalogService.search()
2. HybridSearchEngine BEFORE tuning (equal weights, no bonuses)
3. HybridSearchEngine AFTER one controlled tuning change
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from catalog import CatalogService
from product_agent.catalog_boundary import CatalogGateway
from product_agent.search import FastEmbedder, HybridSearchEngine, ScoringConfig

EVAL_PATH = Path(__file__).resolve().parent.parent / "eval" / "queries.json"


async def evaluate_config(
    name: str,
    gateway: CatalogGateway,
    embedder: FastEmbedder,
    config: ScoringConfig,
    queries: list[dict],
) -> dict:
    engine = HybridSearchEngine(gateway, embedder=embedder, config=config)
    passed = 0
    auto_selected = 0
    clarify = 0
    no_results = 0
    failures: list[str] = []
    details: list[dict] = []

    for row in queries:
        q = row["query"]
        exp_id = row["expected_id"]
        res = await engine.search_async(q)
        top1_id = res.candidates[0].product.id if res.candidates else None
        ok = top1_id == exp_id
        passed += int(ok)
        if res.status == "auto_selected":
            auto_selected += 1
        elif res.status == "needs_clarification":
            clarify += 1
        else:
            no_results += 1

        if not ok:
            failures.append(q)
        details.append(
            {
                "query": q,
                "expected_id": exp_id,
                "got_id": top1_id,
                "status": res.status,
                "ok": ok,
                "top1_score": res.candidates[0].raw_score if res.candidates else 0.0,
                "sem": res.candidates[0].semantic_score if res.candidates else 0.0,
                "kw": res.candidates[0].keyword_score if res.candidates else 0.0,
            }
        )

    print(f"\n=== {name} ===")
    print(f"Top-1 Accuracy : {passed}/{len(queries)} ({100 * passed / len(queries):.1f}%)")
    print(f"Routing        : auto_selected={auto_selected}, needs_clarification={clarify}, no_results={no_results}")
    print(f"Failing queries ({len(failures)}): {failures}")
    for d in details:
        mark = "PASS" if d["ok"] else "FAIL"
        print(
            f"  [{mark}] {d['query']!r:35} exp={d['expected_id']} got={d['got_id']} "
            f"({d['status']}, raw={d['top1_score']:.3f}, sem={d['sem']:.3f}, kw={d['kw']:.3f})"
        )
    return {"passed": passed, "failures": failures, "details": details}


async def main() -> None:
    queries = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    svc = CatalogService()
    svc_hits = sum(
        1 for q in queries if (res := svc.search(q["query"], limit=1)) and res[0]["id"] == q["expected_id"]
    )
    svc_fails = [
        q["query"]
        for q in queries
        if not ((res := svc.search(q["query"], limit=1)) and res[0]["id"] == q["expected_id"])
    ]
    print(f"Reference CatalogService.search(): {svc_hits}/{len(queries)} | Failing: {svc_fails}")

    gateway = CatalogGateway(svc)
    embedder = FastEmbedder()

    before_cfg = ScoringConfig(
        semantic_weight=0.50,
        keyword_weight=0.50,
        exact_code_bonus=0.0,
        exact_name_bonus=0.0,
        dual_match_bonus=0.0,
    )
    after_cfg = ScoringConfig(
        semantic_weight=0.55,
        keyword_weight=0.45,
        exact_code_bonus=0.35,
        exact_name_bonus=0.20,
        dual_match_bonus=0.15,
    )

    r1 = await evaluate_config("BEFORE (50/50 semantic+keyword, no bonuses)", gateway, embedder, before_cfg, queries)
    r2 = await evaluate_config("AFTER (55/45 + exact_code/name + dual_match bonuses)", gateway, embedder, after_cfg, queries)

    fixed = sorted(set(r1["failures"]) - set(r2["failures"]))
    regressed = sorted(set(r2["failures"]) - set(r1["failures"]))
    print("\n=== DIFF (BEFORE -> AFTER) ===")
    print(f"Fixed    ({len(fixed)}): {fixed}")
    print(f"Regressed({len(regressed)}): {regressed}")


if __name__ == "__main__":
    asyncio.run(main())
