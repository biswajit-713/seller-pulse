from seller_pulse.inventory import check_inventory_status, list_low_stock
from seller_pulse.sales import get_stock_velocity

SELLER = "SELLER-001"
FLAGGED = {"SKU-1013", "SKU-1020"}


def test_check_inventory_flags_only_the_two_fixture_skus():
    for n in range(1001, 1151):
        sku = f"SKU-{n}"
        result = check_inventory_status(SELLER, sku)
        if result["ok"]:
            assert result["data"]["active_with_zero_stock"] == (sku in FLAGGED), sku


def test_low_stock_flags_and_counts():
    data = list_low_stock(SELLER, 100)["data"]
    assert {i["sku"] for i in data["items"] if i["active_with_zero_stock"]} == FLAGGED
    assert data["active_with_zero_stock_count"] == 2


def test_velocity_items_flag():
    data = get_stock_velocity(SELLER, "last_30_days", mode="restock")["data"]
    assert {i["sku"] for i in data["items"] if i["active_with_zero_stock"]} <= FLAGGED
    assert all("active_with_zero_stock" in i for i in data["items"])
