"""Behavior tests for AgentState and add_shortlist_items reducer."""

from product_agent.state import add_shortlist_items


def test_append_from_none_state():
    result = add_shortlist_items(None, [{"id": "P-0001", "name": "Hex Bolt", "quantity": 5}])
    assert result == [{"id": "P-0001", "name": "Hex Bolt", "quantity": 5}]


def test_merge_same_id_sums_quantities_and_preserves_order():
    existing = [
        {"id": "P-0001", "name": "Hex Bolt", "quantity": 2, "price": 1.85},
        {"id": "P-0004", "name": "Hex Nut", "quantity": 10, "price": 0.35},
    ]
    incoming = [
        {"id": "P-0001", "name": "Hex Bolt", "quantity": 3, "price": 1.85},
        {"id": "P-0005", "name": "Flat Washer", "quantity": 4, "price": 0.12},
    ]
    result = add_shortlist_items(existing, incoming)

    assert [x["id"] for x in result] == ["P-0001", "P-0004", "P-0005"]
    assert result[0]["quantity"] == 5
    assert result[1]["quantity"] == 10
    assert result[2]["quantity"] == 4
    # Existing state must not be mutated
    assert existing[0]["quantity"] == 2


def test_replace_signal_clears_and_resets():
    existing = [{"id": "P-0001", "quantity": 5}]
    replaced = add_shortlist_items(
        existing,
        {
            "_replace": True,
            "items": [
                {"id": "P-0002", "quantity": 2},
                {"id": "P-0002", "quantity": 3},
            ],
        },
    )
    assert replaced == [{"id": "P-0002", "quantity": 5}]


def test_replace_signal_with_empty_list_clears_shortlist():
    existing = [{"id": "P-0001", "quantity": 5}]
    cleared = add_shortlist_items(existing, {"_replace": True, "items": []})
    assert cleared == []
