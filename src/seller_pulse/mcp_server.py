"""MCP server exposing the sales and inventory tools over stdio.

Run: `uv run python -m seller_pulse.mcp_server` (needs `SELLER_ID`).

Wrappers only, over the same domain functions as `tools.py`, with the same names and the same
description strings (imported, not retyped) — the two transports must not drift.

`seller_id` is closed over from `Settings`, never a tool argument, for the same reason as in
`tools.py` (see `docs/tools.md` §1).

Envelope errors (`ok: false`, e.g. `UNKNOWN_SKU`) are returned as normal results, not MCP
`isError`: a bad period or unknown SKU is a valid answer, and a tool-failure-rate metric must
not count it. FastMCP sets `isError` only when a tool raises — that's reserved for real faults.

stdio transport: stdout carries the protocol, so nothing here may print to it.
"""

from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from seller_pulse.config import Settings, load_settings
from seller_pulse.inventory import check_inventory_status, find_listing, list_low_stock
from seller_pulse.reviews import get_review_summary
from seller_pulse.sales import get_sales_analytics, get_stock_velocity, get_top_products
from seller_pulse.tools import (
    FIND_LISTING_DESCRIPTION,
    INVENTORY_DESCRIPTION,
    GROUP_BY_DESCRIPTION,
    HAS_REVIEWS_DESCRIPTION,
    LIMIT_DESCRIPTION,
    LISTING_NAME_DESCRIPTION,
    LOW_STOCK_DESCRIPTION,
    MAX_AVG_RATING_DESCRIPTION,
    MAX_STOCK_DESCRIPTION,
    MAX_UNITS_SOLD_DESCRIPTION,
    METRIC_DESCRIPTION,
    MIN_REVIEWS_DESCRIPTION,
    MIN_STOCK_DESCRIPTION,
    PERIOD_DESCRIPTION,
    REVIEW_LIMIT_DESCRIPTION,
    REVIEW_RATING_DESCRIPTION,
    REVIEW_SUMMARY_DESCRIPTION,
    SALES_DESCRIPTION,
    SALES_SKU_DESCRIPTION,
    SKU_DESCRIPTION,
    STOCK_ORDER_DESCRIPTION,
    RESTOCK_THRESHOLD_DESCRIPTION,
    STOCK_MODE_DESCRIPTION,
    STOCK_VELOCITY_DESCRIPTION,
    THRESHOLD_DESCRIPTION,
    TOP_PRODUCTS_DESCRIPTION,
)


def build_server(settings: Settings) -> FastMCP:
    """MCP server with the analytics tools, seller_id closed over from settings."""
    seller_id = settings.seller_id
    server = FastMCP("seller-pulse")

    @server.tool(name="get_sales_analytics", description=SALES_DESCRIPTION)
    def sales(
        period: Annotated[str, Field(description=PERIOD_DESCRIPTION)],
        sku: Annotated[str | None, Field(description=SALES_SKU_DESCRIPTION)] = None,
    ) -> dict:
        return get_sales_analytics(seller_id, period, sku)

    @server.tool(name="check_inventory_status", description=INVENTORY_DESCRIPTION)
    def inventory(sku: Annotated[str, Field(description=SKU_DESCRIPTION)]) -> dict:
        return check_inventory_status(seller_id, sku)

    @server.tool(name="find_listing", description=FIND_LISTING_DESCRIPTION)
    def listing(name: Annotated[str, Field(description=LISTING_NAME_DESCRIPTION)]) -> dict:
        return find_listing(seller_id, name)

    @server.tool(name="list_low_stock", description=LOW_STOCK_DESCRIPTION)
    def low_stock(threshold: Annotated[int, Field(description=THRESHOLD_DESCRIPTION)]) -> dict:
        return list_low_stock(seller_id, threshold)

    @server.tool(name="get_top_products", description=TOP_PRODUCTS_DESCRIPTION)
    def top_products(
        period: Annotated[str, Field(description=PERIOD_DESCRIPTION)],
        metric: Annotated[str, Field(description=METRIC_DESCRIPTION)] = "revenue",
        limit: Annotated[int, Field(description=LIMIT_DESCRIPTION)] = 5,
        group_by: Annotated[str, Field(description=GROUP_BY_DESCRIPTION)] = "sku",
    ) -> dict:
        return get_top_products(seller_id, period, metric, limit, group_by)

    @server.tool(name="get_stock_velocity", description=STOCK_VELOCITY_DESCRIPTION)
    def stock_velocity(
        period: Annotated[str, Field(description=PERIOD_DESCRIPTION)],
        mode: Annotated[str | None, Field(description=STOCK_MODE_DESCRIPTION)] = None,
        min_stock: Annotated[int | None, Field(description=MIN_STOCK_DESCRIPTION)] = None,
        max_stock: Annotated[int | None, Field(description=MAX_STOCK_DESCRIPTION)] = None,
        order: Annotated[str | None, Field(description=STOCK_ORDER_DESCRIPTION)] = None,
        limit: Annotated[int | None, Field(description=LIMIT_DESCRIPTION)] = None,
        max_units_sold: Annotated[int | None, Field(description=MAX_UNITS_SOLD_DESCRIPTION)] = None,
        restock_threshold: Annotated[int | None, Field(description=RESTOCK_THRESHOLD_DESCRIPTION)] = None,
    ) -> dict:
        return get_stock_velocity(
            seller_id,
            period,
            mode=mode,
            restock_threshold=restock_threshold,
            min_stock=min_stock,
            max_stock=max_stock,
            order=order,
            limit=limit,
            max_units_sold=max_units_sold,
        )

    @server.tool(name="get_review_summary", description=REVIEW_SUMMARY_DESCRIPTION)
    def review_summary(
        has_reviews: Annotated[bool | None, Field(description=HAS_REVIEWS_DESCRIPTION)] = None,
        rating: Annotated[int | None, Field(description=REVIEW_RATING_DESCRIPTION)] = None,
        max_avg_rating: Annotated[float | None, Field(description=MAX_AVG_RATING_DESCRIPTION)] = None,
        limit: Annotated[int, Field(description=REVIEW_LIMIT_DESCRIPTION)] = 20,
        min_reviews: Annotated[int | None, Field(description=MIN_REVIEWS_DESCRIPTION)] = None,
    ) -> dict:
        return get_review_summary(seller_id, has_reviews, rating, max_avg_rating, limit, min_reviews)

    return server


if __name__ == "__main__":
    build_server(load_settings()).run()  # stdio
