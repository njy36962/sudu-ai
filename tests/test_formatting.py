"""Tests for <= 2,000-character tool payload enforcement and shortlist totals."""

from product_agent.catalog_boundary import CatalogGateway
from product_agent.formatting import (
    MAX_TOOL_CHARS,
    format_product_details,
    format_search_choice,
    format_shortlist,
    serialize_tool_payload,
)


def test_p0061_oversized_product_fits_under_2000_chars():
    gw = CatalogGateway()
    p61 = gw.get_product("P-0061")
    payload = {"status": "ok", "product": format_product_details(p61)}
    # Also test top-level description truncation path
    flat_payload = {"status": "ok", **format_product_details(p61)}

    assert len(serialize_tool_payload(payload)) <= MAX_TOOL_CHARS
    assert len(serialize_tool_payload(flat_payload)) <= MAX_TOOL_CHARS


def test_five_clarification_choices_fit_under_2000_chars():
    gw = CatalogGateway()
    choices = [format_search_choice(p, 0.72) for p in gw.all_products()[:5]]
    payload = {
        "status": "needs_clarification",
        "question": "Multiple products matched. Which one would you like?",
        "choices": choices,
    }
    serialized = serialize_tool_payload(payload)
    assert len(serialized) <= MAX_TOOL_CHARS


def test_large_shortlist_fits_under_2000_chars_and_handles_null_price():
    gw = CatalogGateway()
    products = gw.all_products()[:25]
    items = [
        {**p.to_summary_dict(), "quantity": 2}
        for p in products
    ]
    summary = format_shortlist(items)
    serialized = serialize_tool_payload(summary)

    assert len(serialized) <= MAX_TOOL_CHARS
    assert summary["total_items"] == 25
    assert summary["total_quantity"] == 50
    # Verify null price handling explicitly
    unpriced = format_shortlist([
        {**gw.get_product("P-0053").to_summary_dict(), "quantity": 2},  # price=None
        {**gw.get_product("P-0001").to_summary_dict(), "quantity": 10}, # price=1.85
    ])
    assert unpriced["subtotal"] == 18.5
    assert unpriced["unpriced_ids"] == ["P-0053"]
