"""Formatting and strict <= 2,000-character payload serialization."""

from __future__ import annotations

import json
from typing import Any

from product_agent.catalog_boundary import Product

MAX_TOOL_CHARS = 2000


def truncate_text(text: str, max_len: int) -> str:
    """Truncate text cleanly at a word boundary when it exceeds `max_len`."""
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    suffix = "... [truncated]"
    if max_len <= len(suffix):
        return text[:max_len]
    cut = text[: max_len - len(suffix)]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + suffix


def _stock_status(stock: int | None) -> str:
    if stock is None:
        return "unknown"
    if stock <= 0:
        return "out_of_stock"
    return "in_stock"


def format_product_details(product: Product) -> dict[str, Any]:
    """Build a complete yet bounded product detail payload."""
    return {
        "id": product.id,
        "code": product.code,
        "name": product.name,
        "category": product.category,
        "price": product.price,
        "currency": product.currency,
        "uom": product.uom,
        "stock": product.stock,
        "stock_status": _stock_status(product.stock),
        "description": truncate_text(product.description, 1200),
    }


def format_search_choice(product: Product, score: float) -> dict[str, Any]:
    """Compact product representation for clarification lists (up to 5 items)."""
    return {
        "id": product.id,
        "code": product.code,
        "name": product.name,
        "price": product.price,
        "currency": product.currency,
        "uom": product.uom,
        "stock": product.stock,
        "score": round(score, 3),
        "summary": truncate_text(product.description, 85),
    }


def format_shortlist(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Format shortlist items and compute running subtotal safely."""
    formatted_items: list[dict[str, Any]] = []
    subtotal = 0.0
    total_qty = 0
    unpriced_ids: list[str] = []
    currency = "MYR"

    for item in items:
        qty = int(item.get("quantity", 0))
        price = item.get("price")
        item_currency = item.get("currency") or "MYR"
        currency = item_currency
        total_qty += qty

        if price is None:
            unpriced_ids.append(str(item["id"]))
            line_total = None
        else:
            line_total = round(float(price) * qty, 2)
            subtotal += line_total

        formatted_items.append(
            {
                "id": item["id"],
                "code": item.get("code", ""),
                "name": item.get("name", ""),
                "quantity": qty,
                "uom": item.get("uom", "PCS"),
                "unit_price": price,
                "line_total": line_total,
                "currency": item_currency,
            }
        )

    return {
        "status": "ok",
        "total_items": len(formatted_items),
        "total_quantity": total_qty,
        "subtotal": round(subtotal, 2),
        "currency": currency,
        "unpriced_ids": unpriced_ids,
        "items": formatted_items,
    }


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def serialize_tool_payload(payload: dict[str, Any], max_chars: int = MAX_TOOL_CHARS) -> str:
    """Serialize a tool response dict to JSON guaranteed to fit in `max_chars`."""
    data = dict(payload)
    encoded = _dumps(data)
    if len(encoded) <= max_chars:
        return encoded

    # 1. Trim long description if present
    if isinstance(data.get("description"), str):
        for cap in (800, 400, 150):
            data["description"] = truncate_text(data["description"], cap)
            encoded = _dumps(data)
            if len(encoded) <= max_chars:
                return encoded

    # 2. Drop per-choice summaries if a clarification list is still oversized
    if isinstance(data.get("choices"), list):
        data["choices"] = [
            {k: v for k, v in c.items() if k != "summary"} if isinstance(c, dict) else c
            for c in data["choices"]
        ]
        encoded = _dumps(data)
        if len(encoded) <= max_chars:
            return encoded

    # 3. Trim tail items from large shortlists while keeping exact totals
    if isinstance(data.get("items"), list) and len(data["items"]) > 1:
        kept = list(data["items"])
        while len(kept) > 1 and len(_dumps({**data, "items": kept, "items_omitted": len(data["items"]) - len(kept)})) > max_chars:
            kept.pop()
        data["items_omitted"] = len(data["items"]) - len(kept)
        data["items"] = kept
        encoded = _dumps(data)
        if len(encoded) <= max_chars:
            return encoded

    # 4. Final hard guard
    return encoded[:max_chars]
