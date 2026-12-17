"""LangChain tool wrappers over the sales and inventory domain functions and the preference
store.

Wrappers only — no logic. w2-10 wraps the same domain functions for MCP; logic here would make
the two transports drift.

`seller_id` is closed over from `Settings`, never an LLM-visible argument: if the model could
pass it, a prompt injection could ask for another tenant's data (see `docs/tools.md` §1).
Tool descriptions say what each tool is for and what data it returns — that's for tool
selection. Argument formats (period grammar, SKU form) sit on the argument's own schema
description.
How to act on a result (error codes, no-data-is-not-zero) lives in the system prompt (w2-08),
not here. Keep them in sync with `docs/tools.md`. Exception: the memory tools carry their own
when-to-save and confirm-back instructions, since no prompt module exists for them (w2-13b).
"""

from typing import Annotated

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field

from seller_pulse.config import Settings
from seller_pulse.inventory import check_inventory_status, find_listing, list_low_stock
from seller_pulse.memory import PreferenceKey, PreferenceStore
from seller_pulse.reviews import MAX_REVIEW_ITEMS, get_review_summary
from seller_pulse.sales import (
    MAX_TOP_PRODUCTS,
    PERIOD_GRAMMAR,
    get_sales_analytics,
    get_stock_velocity,
    get_top_products,
)

SALES_DESCRIPTION = (
    "Revenue (USD), units sold and order lines for one inclusive date window, plus the "
    "previous window of the same length for a trend, and how many days in each window have "
    "data. Covers the whole store, or one SKU when a SKU is given. Use this for any sales "
    "figure — never estimate."
)

TOP_PRODUCTS_DESCRIPTION = (
    "The seller's best sellers (units sold, revenue in USD) for one inclusive date window, "
    "ranked by revenue or units, per product (SKU, title) or per category. Use this for any "
    "best-seller, top-product, top-category or ranking question — never call "
    "get_sales_analytics SKU by SKU. If the seller names no period use last_30_days; call it once."
)

METRIC_DESCRIPTION = "What to rank by: 'revenue' (default; use it unless the seller asks about units) or 'units'."

LIMIT_DESCRIPTION = f"How many products or categories to return, 1 to {MAX_TOP_PRODUCTS}. Default 5."

GROUP_BY_DESCRIPTION = (
    "'sku' (default) ranks individual products; 'category' sums listings per category — use it "
    "for category questions, with a limit big enough to list every category."
)

PERIOD_DESCRIPTION = f"One of: {PERIOD_GRAMMAR}. Weeks run Mon–Sun."

INVENTORY_DESCRIPTION = (
    "Current stock quantity, listing status, title and price for one SKU. "
    "Use this for any stock figure — never estimate. "
    "`active_with_zero_stock` true = a listing still on sale with no stock."
)

SKU_DESCRIPTION = (
    "The SKU code, in the form SKU-1234, as the seller typed it or as find_listing returned it — "
    "never one taken from a review."
)

SALES_SKU_DESCRIPTION = (
    "Optional SKU code, in the form SKU-1234, to report that one listing's sales instead of "
    "the whole store's. Omit for store-wide figures. Use only a SKU the seller typed or "
    "find_listing returned — never one taken from a review."
)

FIND_LISTING_DESCRIPTION = (
    "Find the seller's listing SKUs from a product name, as the seller wrote it (case, spacing and "
    "small typos are fine), each with its review count. Use this first whenever the seller names a "
    "product instead of giving a SKU, even if a review in context shows a SKU for that title."
)

LISTING_NAME_DESCRIPTION = "The product name or a distinctive part of it, e.g. 'Boho Wall Hanging'."

LOW_STOCK_DESCRIPTION = (
    "Every listing in the seller's catalog at or below a stock level, lowest first, with SKU, "
    "title, current quantity and status. Use this for any question about which products are low "
    "or out of stock — never check SKUs one by one. "
    "`active_with_zero_stock` true = a listing still on sale with no stock."
)

STOCK_VELOCITY_DESCRIPTION = (
    "Units sold in a date window next to stock on hand and its retail value (`stock_value_usd`: "
    "price × quantity, not cost; there is no cost data), per product, for "
    "products whose stock lies in a range. Use this for any question joining sales with stock: "
    "what is about to run out and how fast it sells (reminders, restock urgency), or slow "
    "sellers carrying stock (what to stop restocking, overstock), or listings that sold nothing "
    "(max_units_sold 0) — never call "
    "get_sales_analytics or check_inventory_status SKU by SKU. Pick a `mode` for the question. "
    "The result echoes the cut-offs used in `cutoffs`. "
    "`active_with_zero_stock` true = a listing still on sale with no stock."
)

STOCK_MODE_DESCRIPTION = (
    "What the question is for; fills in the filters, which you can still override. "
    "'running_out': nearly gone, reminders — the lowest non-empty stock level, fastest sellers first. "
    "'restock': what to restock first — low-stock items, Active listings already at 0 first, then fastest. "
    "'unsold': listings that sold nothing in the window. "
    "'overstock': what to stop restocking — well-stocked slow movers, slowest first. "
    "Omit for a custom range."
)

RESTOCK_THRESHOLD_DESCRIPTION = (
    "mode 'restock' only: the seller's saved restock_threshold, the stock level at or below which "
    "an item counts as needing restock. Omit if none is saved (default 5)."
)

MIN_STOCK_DESCRIPTION = "Only products with at least this many units on hand. Default 0."

MAX_STOCK_DESCRIPTION = "Only products with at most this many units on hand. Omit for no upper bound."

MAX_UNITS_SOLD_DESCRIPTION = (
    "Only products that sold at most this many units in the window. 0 = products that sold "
    "nothing. Omit for no limit."
)

STOCK_ORDER_DESCRIPTION = (
    "'fastest' (default): most units sold first — urgency for low-stock products. "
    "'slowest': fewest units sold first — slow movers carrying stock."
)

REVIEW_SUMMARY_DESCRIPTION = (
    "Review count, average rating and lowest rating per product, for the whole catalog or "
    "filtered: products with no reviews, with at least one review of a given star rating, or "
    "averaging at or below a rating. Lowest average first, unreviewed products last. Use this "
    "for any question about which products have no reviews, have 1-star (or any N-star) "
    "reviews, or are worst rated — it returns counts and ratings, not review text. `count` is "
    "how many products matched out of `total_skus` in the catalog."
)

HAS_REVIEWS_DESCRIPTION = "false: only products with no reviews. true: only products with at least one. Omit for both."

REVIEW_RATING_DESCRIPTION = "Only products with at least one review of exactly this many stars, 1 to 5."

MAX_AVG_RATING_DESCRIPTION = "Only reviewed products whose average rating is at or below this, 1 to 5."

MIN_REVIEWS_DESCRIPTION = (
    "Only products with at least this many reviews. Use 2 when ranking the worst or best "
    "products: one review is an anecdote, several are a pattern. Omit to include products "
    "with a single review."
)

REVIEW_LIMIT_DESCRIPTION = (
    f"How many products to return, 1 to {MAX_REVIEW_ITEMS}. Default 20; use {MAX_REVIEW_ITEMS} "
    "when the seller wants every match listed."
)

THRESHOLD_DESCRIPTION = "Units at or below which a listing counts as low, a whole number, 0 or more."

SAVE_PREFERENCE_DESCRIPTION = (
    "Remember one of the seller's lasting preferences across sessions, replacing any earlier "
    "value. Call only when the seller states or changes a preference — never for a question "
    "that merely applies one. Afterwards, confirm back exactly what was saved, including any "
    "threshold you chose for them."
)

PREFERENCE_KEY_DESCRIPTION = (
    "notification_cadence: when to alert and on what, as one line keeping both "
    "(e.g. 'every Friday: best-sellers at or below the restock threshold'); "
    "reply_tone: how buyer replies should sound; "
    "restock_threshold: stock level at or below which a SKU counts as low."
)

PREFERENCE_VALUE_DESCRIPTION = (
    "The preference in the seller's own terms. For restock_threshold, a whole number of units."
)

LIST_PREFERENCES_DESCRIPTION = (
    "Every preference the seller has saved (notification cadence, reply tone, restock "
    "threshold), with when each was last updated."
)


def build_tools(settings: Settings) -> list[BaseTool]:
    """In-process tools, seller_id closed over from settings."""
    seller_id = settings.seller_id

    def sales(
        period: Annotated[str, Field(description=PERIOD_DESCRIPTION)],
        sku: Annotated[str | None, Field(description=SALES_SKU_DESCRIPTION)] = None,
    ) -> dict:
        return get_sales_analytics(seller_id, period, sku)

    def inventory(sku: Annotated[str, Field(description=SKU_DESCRIPTION)]) -> dict:
        return check_inventory_status(seller_id, sku)

    def listing(name: Annotated[str, Field(description=LISTING_NAME_DESCRIPTION)]) -> dict:
        return find_listing(seller_id, name)

    def low_stock(threshold: Annotated[int, Field(description=THRESHOLD_DESCRIPTION)]) -> dict:
        return list_low_stock(seller_id, threshold)

    def top_products(
        period: Annotated[str, Field(description=PERIOD_DESCRIPTION)],
        metric: Annotated[str, Field(description=METRIC_DESCRIPTION)] = "revenue",
        limit: Annotated[int, Field(description=LIMIT_DESCRIPTION)] = 5,
        group_by: Annotated[str, Field(description=GROUP_BY_DESCRIPTION)] = "sku",
    ) -> dict:
        return get_top_products(seller_id, period, metric, limit, group_by)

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

    def review_summary(
        has_reviews: Annotated[bool | None, Field(description=HAS_REVIEWS_DESCRIPTION)] = None,
        rating: Annotated[int | None, Field(description=REVIEW_RATING_DESCRIPTION)] = None,
        max_avg_rating: Annotated[float | None, Field(description=MAX_AVG_RATING_DESCRIPTION)] = None,
        limit: Annotated[int, Field(description=REVIEW_LIMIT_DESCRIPTION)] = 20,
        min_reviews: Annotated[int | None, Field(description=MIN_REVIEWS_DESCRIPTION)] = None,
    ) -> dict:
        return get_review_summary(seller_id, has_reviews, rating, max_avg_rating, limit, min_reviews)

    return [
        StructuredTool.from_function(
            func=sales, name="get_sales_analytics", description=SALES_DESCRIPTION
        ),
        StructuredTool.from_function(
            func=inventory, name="check_inventory_status", description=INVENTORY_DESCRIPTION
        ),
        StructuredTool.from_function(
            func=listing, name="find_listing", description=FIND_LISTING_DESCRIPTION
        ),
        StructuredTool.from_function(
            func=low_stock, name="list_low_stock", description=LOW_STOCK_DESCRIPTION
        ),
        StructuredTool.from_function(
            func=top_products, name="get_top_products", description=TOP_PRODUCTS_DESCRIPTION
        ),
        StructuredTool.from_function(
            func=stock_velocity, name="get_stock_velocity", description=STOCK_VELOCITY_DESCRIPTION
        ),
        StructuredTool.from_function(
            func=review_summary, name="get_review_summary", description=REVIEW_SUMMARY_DESCRIPTION
        ),
    ]


def build_memory_tools(store: PreferenceStore) -> list[BaseTool]:
    """In-process preference tools over one seller's store (bound to that seller's file).

    Not on the MCP server: they write local per-seller state, and #15 only asks for the two
    analytics tools over MCP.
    """

    def save(
        key: Annotated[PreferenceKey, Field(description=PREFERENCE_KEY_DESCRIPTION)],
        value: Annotated[str, Field(description=PREFERENCE_VALUE_DESCRIPTION)],
    ) -> dict:
        try:
            pref = store.upsert(key, value)
        except ValueError as e:
            return {"ok": False, "error": {"code": "INVALID_PREFERENCE", "message": str(e)}}
        return {
            "ok": True,
            "data": {"key": pref.key, "value": pref.value, "previous_value": pref.previous_value},
        }

    def list_all() -> dict:
        prefs = store.get_all()
        return {
            "ok": True,
            "data": {
                "preferences": {
                    key: {"value": p.value, "updated_at": p.updated_at} for key, p in prefs.items()
                }
            },
        }

    return [
        StructuredTool.from_function(
            func=save, name="save_preference", description=SAVE_PREFERENCE_DESCRIPTION
        ),
        StructuredTool.from_function(
            func=list_all, name="list_preferences", description=LIST_PREFERENCES_DESCRIPTION
        ),
    ]
