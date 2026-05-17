import pandas as pd
import pytest

from data import get_catalog, get_customer_profile, get_customers, get_order_history


def test_catalog_loads():
    """Catalog loads as a non-empty DataFrame with the expected columns."""
    df = get_catalog()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert {"catalog_id", "sku", "catalog_description"}.issubset(df.columns)


def test_catalog_no_inactive():
    """get_catalog returns only active products — no 'N' rows present."""
    df = get_catalog()
    assert (df["active"] == "Y").all()


def test_order_history_loads():
    """Order history loads as a non-empty DataFrame with the expected columns."""
    df = get_order_history()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert {"customer_id", "customer_name", "order_date", "sku", "quantity"}.issubset(df.columns)


def test_order_history_date_parsed():
    """order_date column is datetime dtype, not a raw string."""
    df = get_order_history()
    assert pd.api.types.is_datetime64_any_dtype(df["order_date"])


def test_customers_returns_list():
    """get_customers returns a non-empty list of dicts each with 'id' and 'name' keys."""
    customers = get_customers()
    assert isinstance(customers, list)
    assert len(customers) > 0
    for c in customers:
        assert isinstance(c, dict)
        assert "id" in c
        assert "name" in c


def test_customers_no_duplicates():
    """Each customer id appears exactly once in the returned list."""
    ids = [c["id"] for c in get_customers()]
    assert len(ids) == len(set(ids))


def test_customers_sorted():
    """Customers are returned in ascending order by id."""
    ids = [c["id"] for c in get_customers()]
    assert ids == sorted(ids)


def test_customer_profile_known_customer():
    """CUST-001 profile is non-empty, contains STEEL ZINC, and all values are in [0, 1]."""
    profile = get_customer_profile("CUST-001")
    assert isinstance(profile, dict)
    assert profile
    assert "STEEL ZINC" in profile
    assert all(0.0 <= v <= 1.0 for v in profile.values())


def test_customer_profile_pharma():
    """CUST-002 orders only 18-8 SS plain parts, so 18-8 SS normalizes to 1.0."""
    profile = get_customer_profile("CUST-002")
    assert "18-8 SS" in profile
    assert profile["18-8 SS"] == 1.0


def test_customer_profile_unknown():
    """Unknown customer_id returns an empty dict without raising."""
    profile = get_customer_profile("CUST-999")
    assert isinstance(profile, dict)
    assert profile == {}


def test_customer_profile_all_values_normalized():
    """CUST-003 profile max is exactly 1.0 and no value exceeds 1.0."""
    profile = get_customer_profile("CUST-003")
    assert max(profile.values()) == 1.0
    assert all(v <= 1.0 for v in profile.values())
