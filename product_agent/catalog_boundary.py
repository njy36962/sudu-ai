"""Boundary adapter around the read-only CatalogService.

Normalizes messy catalog fields (trailing whitespace in SKUs, Unicode dashes,
null prices/stock) into clean domain objects and works around the broken
`category` filter in `CatalogService.search()`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from catalog import CatalogService, ProductNotFound

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_text(text: str) -> str:
    """Lowercase, replace Unicode dashes with ASCII hyphens, and collapse spaces."""
    cleaned = text.replace("\u2013", "-").replace("\u2014", "-")
    return _WHITESPACE_RE.sub(" ", cleaned.strip().lower())


def normalize_code(code: str) -> str:
    """Normalize a SKU/code string for reliable matching."""
    return normalize_text(code)


def compact_alnum(text: str) -> str:
    """Strip all non-alphanumeric characters after text normalization."""
    return _NON_ALNUM_RE.sub("", normalize_text(text))


@dataclass(frozen=True)
class Product:
    """Normalized catalog item."""

    id: str
    code: str
    code_clean: str
    name: str
    category: str
    description: str
    price: float | None
    currency: str
    uom: str
    stock: int | None

    @classmethod
    def from_raw(cls, row: dict[str, Any]) -> Product:
        raw_code = str(row["code"])
        raw_price = row.get("price")
        raw_stock = row.get("stock")
        return cls(
            id=str(row["id"]),
            code=raw_code.strip(),
            code_clean=normalize_code(raw_code),
            name=str(row["name"]).strip(),
            category=str(row["category"]).strip(),
            description=str(row["description"]).strip(),
            price=float(raw_price) if raw_price is not None else None,
            currency=str(row.get("currency", "MYR")),
            uom=str(row.get("uom", "PCS")),
            stock=int(raw_stock) if raw_stock is not None else None,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact representation safe for state and tool outputs."""
        return {
            "id": self.id,
            "code": self.code,
            "name": self.name,
            "category": self.category,
            "price": self.price,
            "currency": self.currency,
            "uom": self.uom,
            "stock": self.stock,
        }


class CatalogGateway:
    """Thin boundary wrapper around `CatalogService`."""

    def __init__(self, service: CatalogService | None = None) -> None:
        self._svc = service or CatalogService(page_mode="strict")
        self._products = [Product.from_raw(row) for row in self._svc.all_products()]
        self._by_id = {p.id: p for p in self._products}

    def all_products(self) -> list[Product]:
        return list(self._products)

    def list_categories(self) -> list[str]:
        return self._svc.list_categories()

    def get_product(self, product_id: str) -> Product:
        clean_id = product_id.strip()
        if clean_id in self._by_id:
            return self._by_id[clean_id]
        # Delegate to CatalogService so ProductNotFound semantics stay identical
        raw = self._svc.get_product(clean_id)
        return Product.from_raw(raw)

    async def search_keyword_async(
        self,
        query: str,
        *,
        category: str | None = None,
        limit: int = 63,
    ) -> list[Product]:
        """Run CatalogService.search_async and apply category filtering correctly."""
        # Fetch full hits because CatalogService.search() ignores `category`
        raw_hits = await self._svc.search_async(query, limit=len(self._products))
        hits = [Product.from_raw(r) for r in raw_hits]
        if category:
            cat_norm = normalize_text(category)
            hits = [p for p in hits if normalize_text(p.category) == cat_norm]
        return hits[:limit]


__all__ = [
    "CatalogGateway",
    "Product",
    "ProductNotFound",
    "compact_alnum",
    "normalize_code",
    "normalize_text",
]
