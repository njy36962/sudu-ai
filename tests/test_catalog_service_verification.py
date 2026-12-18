"""Verification tests for the read-only CatalogService and data/products.json.

Documents and proves the third-party API behaviors and messy-data quirks
before building the agent on top (Write-up Question 2).
"""

import json

import pytest

from catalog import CatalogService, ProductNotFound
from product_agent.catalog_boundary import CatalogGateway


def test_catalog_loads_63_products_and_10_categories():
    svc = CatalogService()
    assert len(svc.all_products()) == 63
    categories = svc.list_categories()
    assert len(categories) == 10
    # Inconsistent singular/plural categories exist in the export
    assert "Electrical" in categories
    assert "Electricals" in categories


def test_get_product_and_not_found():
    svc = CatalogService()
    p = svc.get_product("P-0001")
    assert p["name"] == "Hex Bolt M12 x 50mm"

    with pytest.raises(ProductNotFound):
        svc.get_product("P-9999")


def test_catalog_service_search_ignores_category_bug():
    """CatalogService.search(category=...) filters `rows` for logging only, then
    queries the unfiltered index — returning products outside the requested category.
    """
    svc = CatalogService()
    hits = svc.search("hex bolt", category="Plumbing", limit=10)
    assert len(hits) > 0
    assert all(h["category"] != "Plumbing" for h in hits)


@pytest.mark.asyncio
async def test_gateway_fixes_category_filter_at_boundary():
    gw = CatalogGateway()
    hits = await gw.search_keyword_async("hex bolt", category="Plumbing")
    assert hits == []

    fastener_hits = await gw.search_keyword_async("hex bolt", category="Fasteners")
    assert len(fastener_hits) > 0
    assert all(p.category == "Fasteners" for p in fastener_hits)


def test_legacy_pagination_repeats_last_page():
    strict_svc = CatalogService(page_mode="strict")
    legacy_svc = CatalogService(page_mode="legacy")

    assert strict_svc.search("bolt", limit=5, offset=100) == []
    legacy_out_of_range = legacy_svc.search("bolt", limit=5, offset=100)
    assert len(legacy_out_of_range) > 0


def test_products_json_messy_data_quirks():
    svc = CatalogService()
    p61 = svc.get_product("P-0061")
    assert len(json.dumps(p61)) > 2000  # 3,808 chars — exceeds 2,000-char tool limit

    p11 = svc.get_product("P-0011")
    assert p11["code"] == "CBL-PVC-25 "  # trailing whitespace

    p24 = svc.get_product("P-0024")
    assert "\u2013" in p24["code"]  # Unicode en-dash in MCB–63A–C

    assert svc.get_product("P-0053")["price"] is None
    assert svc.get_product("0090012")["price"] is None
    assert svc.get_product("P-0008")["stock"] is None
    assert svc.get_product("P-0028")["stock"] == 0
