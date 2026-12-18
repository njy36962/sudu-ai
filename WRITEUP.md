# Product catalog research agent: technical write-up

## 1. Hybrid search scoring and trade-offs

`HybridSearchEngine` in `product_agent/search.py` combines local semantic embeddings (`FastEmbedder` running `BAAI/bge-small-en-v1.5` over `"{name} | {code} | {category} | {description[:400]}"`) with normalized keyword matching (`compute_keyword_score` over `name`, `code`, and `description`, folding trailing `.0` in measurements such as `6.0mm` and normalizing whitespace and Unicode en-dashes).

For each candidate product, the formula computes:

- `base = 0.55 * semantic_score + 0.45 * keyword_score`
- `exact_bonus`: `0.35` if the normalized query (or compact alphanumeric form) matches `code`, or `0.20` if it matches `name`.
- `dual_bonus`: `0.15` if `semantic_score >= 0.52` and `keyword_score > 0.0`.
- `raw_score = base + exact_bonus + dual_bonus`, with `confidence = min(1.0, raw_score)`.

Candidates below `min_result_score = 0.25` are dropped. The engine auto-selects the top product only when `confidence >= 0.78` and the raw score gap over the second candidate (`margin_threshold`) is at least `0.08`. Otherwise it returns up to 5 candidates with `status: "needs_clarification"`.

**Why these weights and trade-offs.** Setting `exact_code_bonus` (`0.35`) higher than `exact_name_bonus` (`0.20`) resolves collisions like `"TORQMAX"` in favor of `P-0043` (`code="TORQMAX"`, the actual torque wrench) over `P-0042` (`name="TORQMAX"`, a legacy placeholder). Capping indexed descriptions at 400 characters prevents `P-0061` (3,635 characters) from inflating its vector similarity on unrelated queries. Keeping `min_result_score` at `0.25` instead of `0.35` ensures pure semantic hits without keyword overlap (`0.55 * 0.61 = 0.336`) are not clipped before ranking.

**When auto-select goes wrong.** If a user enters an underspecified query whose keywords match one variant slightly better (for example, missing `"HD"` or material `"brass"` vs. `"nylon"`), `dual_bonus` can push `raw_score` above `0.78` with a `>= 0.08` margin and auto-select the wrong variant instead of asking for clarification.

## 2. Verifying `CatalogService` and `data/products.json`

Before building the agent, I wrote `tests/test_catalog_service_verification.py` to test `CatalogService` and inspect all 63 rows in `data/products.json`.

**Findings in `catalog/service.py`:**
- `CatalogService.search(query, category=...)` has a silent bug at lines 120–129. It filters `rows` by `category` for debug logging, then ignores `rows` and calls `self._index.lookup(query)` against all 63 products. Asking for `"hex bolt"` in `"Plumbing"` still returns fasteners. `CatalogGateway.search_keyword_async()` in `product_agent/catalog_boundary.py` works around this by filtering results by `category` at the boundary.
- `page_mode="legacy"` clamps out-of-range offsets to the final page instead of returning `[]`. We pin `page_mode="strict"`.
- `search_async()` only yields once (`await asyncio.sleep(0)`) before running synchronous `search()`. To make `search_products` genuinely async, `HybridSearchEngine.search_async()` runs `asyncio.to_thread(self.embedder.embed_query, ...)` concurrently with `gateway.search_keyword_async(...)` via `asyncio.gather()`.

**Findings in `data/products.json` and the 2,000-character limit:**
- `P-0061` (`Gate Valve 50mm`) is 3,808 JSON characters (3,635-character description), exceeding the 2,000-character limit on its own.
- `P-0011` has trailing whitespace in `code` (`"CBL-PVC-25 "`).
- `P-0024` uses Unicode en-dashes in `code` (`"MCB–63A–C"`).
- `P-0055` has `code` and `name` swapped (`code="Multi Purpose Lubricant Spray"`, `name="WD-40/400ML"`).
- `P-0053` and `0090012` have `price: null`; `P-0008` has `stock: null`; `P-0028` has `stock: 0`.
- `P-0017` and `P-0018` share the exact `name` `"Cable Gland PG16"` (nylon vs. brass).
- Categories include both `"Electrical"` and `"Electricals"`, and two IDs (`0090012`, `0090013`) do not use the `P-` prefix.

To keep every tool output within 2,000 characters (`product_agent/formatting.py`), `get_product_details` keeps all structured fields (`id`, `code`, `name`, `category`, `price`, `currency`, `uom`, `stock`, `stock_status`) and truncates `description` at 1,200 characters. `search_products` clarification lists drop full descriptions and keep an 85-character `summary` so duplicate names remain distinguishable.

## 3. Evaluation numbers (`eval/queries.json`)

Running `python scripts/run_eval.py` across all 20 pairs:

- **Reference `CatalogService.search()`**: `10/20` (50.0%). Failing queries (10): `['armoured cable 6mm', 'TORQMAX', 'wd40', 'elcb', 'hard hat with vents', 'rust loosener can', 'disposable hand protection', 'fluorescent worker jacket', 'spike arrestor for switchboard', 'dynabolt']`.
- **Hybrid BEFORE** (`50/50` weights, no bonuses): `16/20` (80.0%), 1 auto-selected, 19 clarification. Failing queries (4): `['TORQMAX', 'rust loosener can', 'disposable hand protection', 'dynabolt']`.
- **Hybrid AFTER** (`55/45` weights + `exact_code_bonus=0.35`, `exact_name_bonus=0.20`, `dual_match_bonus=0.15`): `17/20` (85.0%), 7 auto-selected, 13 clarification. Failing queries (3): `['rust loosener can', 'disposable hand protection', 'dynabolt']`.

The tuning change fixed `'TORQMAX'` with zero regressions and lifted unambiguous queries (`FST-HB-M12X50`, `CBL-PVC-25`, `mcb 63 amp c curve`, `TORQMAX`, `tape measure 5m`, `8 way distribution board`, `steel toe boots size 7`) into `auto_selected`. The three remaining failures occur because `"rust loosener can"` lacks any shared word with `P-0055` (`WD-40/400ML`), `"disposable hand protection"` matches `"Protection"` in `P-0029` (`Surge Protection Device`), and `"dynabolt"` is a regional trade name that embeds closer to `P-0009` (`Hex Bolt`) than `P-0007` (`Anchor Bolt`).

## 4. What stops `add_to_shortlist` from accepting an invented `product_id`?

Two things stop completely fabricated IDs: `add_to_shortlist` validates every ID via `CatalogGateway.get_product(product_id)`, which raises `ProductNotFound` for nonexistent IDs like `P-9999` and returns a structured error without touching state.

**What does not stop it:** nothing in the current 3-field `AgentState` (`messages`, `selected_product`, `shortlist`) prevents the model from calling `add_to_shortlist` with a *valid* catalog `product_id` that `search_products` never returned in the conversation (or misreading an ID from context, which we observed when testing `openai/gpt-oss-120b` on Groq). To close that hole, `AgentState` would need a `seen_product_ids` set updated by `search_products` and `get_product_details`, and `add_to_shortlist` would reject any ID not in `seen_product_ids`.

## 5. One improvement with more time

Add a lightweight domain-synonym expansion step (or hybrid query-rewriting dictionary for industrial trade terms like `dynabolt -> anchor bolt` and `elcb -> rccb`) paired with an automated multi-turn agent evaluation suite that tests tool selection, clarification restraint, and state merging end to end against the live LLM.
