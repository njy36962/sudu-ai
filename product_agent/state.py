"""Agent state schema and custom shortlist reducer."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph.message import add_messages


def _merge_items(base: List[Dict[str, Any]], incoming: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    index_by_id: Dict[str, int] = {}

    for item in base:
        pid = item.get("id")
        if not pid:
            continue
        copy = dict(item)
        index_by_id[pid] = len(merged)
        merged.append(copy)

    for item in incoming:
        if not isinstance(item, dict):
            continue
        pid = item.get("id")
        if not pid:
            continue
        qty = int(item.get("quantity", 0))
        if pid in index_by_id:
            idx = index_by_id[pid]
            existing_qty = int(merged[idx].get("quantity", 0))
            for k, v in item.items():
                if k != "quantity" and v is not None:
                    merged[idx][k] = v
            merged[idx]["quantity"] = existing_qty + qty
        else:
            copy = dict(item)
            copy["quantity"] = qty
            index_by_id[pid] = len(merged)
            merged.append(copy)

    return merged


def add_shortlist_items(
    existing: Optional[List[Dict[str, Any]]],
    update: Any,
) -> List[Dict[str, Any]]:
    """Custom reducer for `AgentState.shortlist`.

    - Appends new items.
    - Merges items sharing the same `id` by summing `quantity`.
    - Supports a replace signal (`{"_replace": True, "items": [...]}` or a
      list containing a `{"_replace": True}` sentinel) to clear and reset.
    """
    current = list(existing) if existing else []
    if update is None:
        return current

    if isinstance(update, dict):
        if update.get("_replace") or update.get("replace"):
            new_items = update.get("items", [])
            return _merge_items([], list(new_items))
        return _merge_items(current, [update])

    if isinstance(update, list):
        for entry in update:
            if isinstance(entry, dict) and (entry.get("_replace") or entry.get("replace")):
                if "items" in entry:
                    return _merge_items([], list(entry["items"]))
                remaining = [
                    x for x in update
                    if not (isinstance(x, dict) and (x.get("_replace") or x.get("replace")))
                ]
                return _merge_items([], remaining)
        return _merge_items(current, update)

    return current


class AgentState(TypedDict):
    """LangGraph state for the Product Catalog Research Agent."""

    messages: Annotated[list, add_messages]
    selected_product: Optional[Dict[str, Any]]
    shortlist: Annotated[Optional[List[Dict[str, Any]]], add_shortlist_items]
