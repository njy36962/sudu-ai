"""LangChain tools for product search, details, and shortlist management."""

from __future__ import annotations

import json
from typing import Annotated, Any, Dict, List, Optional, Union

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from product_agent.catalog_boundary import CatalogGateway, ProductNotFound
from product_agent.formatting import (
    format_product_details,
    format_search_choice,
    format_shortlist,
    serialize_tool_payload,
)
from product_agent.search import HybridSearchEngine


def _bounded_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure a returned Dict[str, Any] serializes within 2,000 characters."""
    return json.loads(serialize_tool_payload(payload))


def _validate_quantity(qty: Any) -> int | None:
    if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
        return None
    return qty


def build_tools(gateway: CatalogGateway, search_engine: HybridSearchEngine) -> list:
    """Create the four catalog agent tools bound to the given gateway and search engine."""

    @tool
    async def search_products(
        query: str,
        category: Optional[str] = None,
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
    ) -> Union[Command, Dict[str, Any]]:
        """Search the product catalog by name, SKU code, or description.

        Returns either an auto-selected product (updating `selected_product` in state),
        top 5 choices with `status: "needs_clarification"`, or a friendly `no_results` message.
        """
        result = await search_engine.search_async(query, category=category, limit=5)

        if result.status == "auto_selected" and result.selected is not None:
            details = format_product_details(result.selected.product)
            payload = serialize_tool_payload(
                {
                    "status": "auto_selected",
                    "confidence": result.selected.confidence,
                    "product": details,
                }
            )
            return Command(
                update={
                    "selected_product": details,
                    "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id)],
                }
            )

        if result.status == "needs_clarification":
            return _bounded_dict(
                {
                    "status": "needs_clarification",
                    "question": result.question,
                    "choices": [
                        format_search_choice(c.product, c.confidence)
                        for c in result.candidates
                    ],
                }
            )

        return _bounded_dict(
            {
                "status": "no_results",
                "message": result.message or f"No products matched '{query}'.",
            }
        )

    @tool
    def get_product_details(
        product_id: str,
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
    ) -> Union[Command, Dict[str, Any]]:
        """Get full details (price, stock, description) for one product by its exact `product_id`."""
        try:
            product = gateway.get_product(product_id)
        except ProductNotFound:
            return _bounded_dict(
                {
                    "status": "error",
                    "error": "product_not_found",
                    "message": (
                        f"Product ID '{product_id}' was not found in the catalog. "
                        "Use search_products to find a valid product ID."
                    ),
                }
            )

        details = format_product_details(product)
        payload = serialize_tool_payload({"status": "ok", "product": details})
        return Command(
            update={
                "selected_product": details,
                "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id)],
            }
        )

    @tool
    def add_to_shortlist(
        product_id: Optional[str] = None,
        quantity: int = 1,
        items: Optional[List[Dict[str, Any]]] = None,
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
    ) -> Union[Command, Dict[str, Any]]:
        """Add one product (`product_id`, `quantity`) or multiple products (`items=[{"product_id": ..., "quantity": ...}]`) to the shortlist."""
        raw_requests: list[dict[str, Any]]
        if items is not None:
            raw_requests = list(items)
        elif product_id is not None:
            raw_requests = [{"product_id": product_id, "quantity": quantity}]
        else:
            return _bounded_dict(
                {
                    "status": "error",
                    "error": "missing_product",
                    "message": "Provide either `product_id` and `quantity`, or a non-empty `items` list.",
                }
            )

        if not raw_requests:
            return _bounded_dict(
                {
                    "status": "error",
                    "error": "empty_items",
                    "message": "No items were provided to add to the shortlist.",
                }
            )

        valid_entries: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        for req in raw_requests:
            pid = str(req.get("product_id", "")).strip()
            qty = _validate_quantity(req.get("quantity", 1))
            if not pid:
                errors.append({"product_id": pid, "error": "missing_product_id", "message": "Missing product_id."})
                continue
            if qty is None:
                errors.append(
                    {
                        "product_id": pid,
                        "error": "invalid_quantity",
                        "message": f"Quantity for '{pid}' must be a positive whole number (>= 1).",
                    }
                )
                continue
            try:
                product = gateway.get_product(pid)
            except ProductNotFound:
                errors.append(
                    {
                        "product_id": pid,
                        "error": "product_not_found",
                        "message": f"Product ID '{pid}' does not exist in the catalog.",
                    }
                )
                continue

            valid_entries.append({**product.to_summary_dict(), "quantity": qty})

        if not valid_entries:
            return _bounded_dict(
                {
                    "status": "error",
                    "error": errors[0]["error"],
                    "message": errors[0]["message"],
                    "errors": errors,
                }
            )

        payload_dict: dict[str, Any] = {
            "status": "added" if not errors else "partial_add",
            "added": [
                {"id": e["id"], "name": e["name"], "quantity": e["quantity"]}
                for e in valid_entries
            ],
        }
        if errors:
            payload_dict["errors"] = errors

        return Command(
            update={
                "shortlist": valid_entries,
                "messages": [
                    ToolMessage(
                        content=serialize_tool_payload(payload_dict),
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )

    @tool
    def get_shortlist(
        shortlist: Annotated[Optional[List[Dict[str, Any]]], InjectedState("shortlist")] = None,
    ) -> Dict[str, Any]:
        """Show the current shortlist and running total from agent state."""
        items = list(shortlist) if shortlist else []
        if not items:
            return {
                "status": "empty",
                "message": "Your shortlist is currently empty.",
                "total_items": 0,
                "total_quantity": 0,
                "subtotal": 0.0,
                "currency": "MYR",
                "items": [],
            }
        return _bounded_dict(format_shortlist(items))

    return [search_products, get_product_details, add_to_shortlist, get_shortlist]
