from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

CATALOG_PATH: Path = _PROJECT_ROOT / os.getenv("CATALOG_PATH", "backend/data/catalog.csv")
ORDER_HISTORY_PATH: Path = _PROJECT_ROOT / os.getenv("ORDER_HISTORY_PATH", "backend/data/order_history.csv")
EMBEDDINGS_CACHE: Path = _PROJECT_ROOT / os.getenv("EMBEDDINGS_CACHE", "backend/embeddings/catalog_embs.npy")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
TOP_K: int = int(os.getenv("TOP_K", "3"))
HOST: str = os.getenv("HOST", "127.0.0.1")
PORT: int = int(os.getenv("PORT", "8000"))

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CatalogItem:
    catalog_id: str
    sku: str
    description: str
    active: bool


@dataclass(frozen=True)
class OrderRecord:
    customer_id: str
    customer_name: str
    order_date: str
    sku: str
    description: str
    quantity: int


# ---------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------


def load_catalog() -> pd.DataFrame:
    df = pd.read_csv(CATALOG_PATH, dtype=str)
    df.columns = df.columns.str.strip()
    df["active"] = df["active"].str.strip().str.upper() == "Y"
    return df


def load_order_history() -> pd.DataFrame:
    df = pd.read_csv(ORDER_HISTORY_PATH, dtype=str)
    df.columns = df.columns.str.strip()
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    return df


# ---------------------------------------------------------------------------
# Module-level cache
# ---------------------------------------------------------------------------

_catalog_df: Optional[pd.DataFrame] = None
_order_history_df: Optional[pd.DataFrame] = None


def get_catalog_df() -> pd.DataFrame:
    global _catalog_df
    if _catalog_df is None:
        _catalog_df = load_catalog()
    return _catalog_df


def get_order_history_df() -> pd.DataFrame:
    global _order_history_df
    if _order_history_df is None:
        _order_history_df = load_order_history()
    return _order_history_df


# ---------------------------------------------------------------------------
# Catalog accessors
# ---------------------------------------------------------------------------


def _row_to_catalog_item(row: pd.Series) -> CatalogItem:
    return CatalogItem(
        catalog_id=row["catalog_id"],
        sku=row["sku"],
        description=row["catalog_description"],
        active=bool(row["active"]),
    )


def get_active_catalog_items() -> list[CatalogItem]:
    df = get_catalog_df()
    return [_row_to_catalog_item(row) for _, row in df[df["active"]].iterrows()]


def get_catalog_descriptions() -> list[str]:
    """Ordered descriptions for active items — index aligns with get_active_catalog_items()."""
    df = get_catalog_df()
    return df[df["active"]]["catalog_description"].tolist()


def get_catalog_item_by_sku(sku: str) -> Optional[CatalogItem]:
    df = get_catalog_df()
    match = df[df["sku"] == sku]
    if match.empty:
        return None
    return _row_to_catalog_item(match.iloc[0])


def get_catalog_item_by_id(catalog_id: str) -> Optional[CatalogItem]:
    df = get_catalog_df()
    match = df[df["catalog_id"] == catalog_id]
    if match.empty:
        return None
    return _row_to_catalog_item(match.iloc[0])


# ---------------------------------------------------------------------------
# Order history accessors
# ---------------------------------------------------------------------------


def _row_to_order_record(row: pd.Series) -> OrderRecord:
    return OrderRecord(
        customer_id=row["customer_id"],
        customer_name=row["customer_name"],
        order_date=row["order_date"],
        sku=row["sku"],
        description=row["catalog_description"],
        quantity=int(row["quantity"]),
    )


def get_customers() -> list[dict]:
    df = get_order_history_df()
    return (
        df[["customer_id", "customer_name"]]
        .drop_duplicates()
        .sort_values("customer_id")
        .rename(columns={"customer_id": "id", "customer_name": "name"})
        .to_dict(orient="records")
    )


def get_orders_by_customer(customer_id: str) -> list[OrderRecord]:
    df = get_order_history_df()
    subset = df[df["customer_id"] == customer_id]
    return [_row_to_order_record(row) for _, row in subset.iterrows()]


def get_all_order_records() -> list[OrderRecord]:
    df = get_order_history_df()
    return [_row_to_order_record(row) for _, row in df.iterrows()]


# ---------------------------------------------------------------------------
# Public DataFrame accessors (used by routes and tests)
# ---------------------------------------------------------------------------


def get_catalog() -> pd.DataFrame:
    """Return a DataFrame of active catalog products (active == 'Y')."""
    df = pd.read_csv(CATALOG_PATH, dtype=str)
    df.columns = df.columns.str.strip()
    return df[df["active"].str.strip().str.upper() == "Y"].reset_index(drop=True)


def get_order_history() -> pd.DataFrame:
    """Return a DataFrame of full order history with order_date parsed as datetime."""
    df = pd.read_csv(ORDER_HISTORY_PATH, dtype=str)
    df.columns = df.columns.str.strip()
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df


# ---------------------------------------------------------------------------
# Customer material-preference profile
# ---------------------------------------------------------------------------

MATERIAL_ALIASES: dict[str, list[str]] = {
    "STEEL ZINC": [
        "STEEL ZINC", "STEEL ZN", "STEEL YEL ZINC",
        "STEEL YEL ZN", "STEEL YELLOW ZINC", "STEEL YELLOW ZN",
        "STEEL MECH ZINC", "STEEL MECH ZN",
    ],
    "STEEL PLAIN": [
        "STEEL PLAIN", "STEEL PLN", "STEEL HDG",
        "STEEL BLACK OXIDE",
    ],
    "18-8 SS": [
        "18-8 SS", "18-8SS", "A2 SS", "316 SS",
    ],
    "SS ZINC": [
        "SS ZINC", "SS ZN", "SS YEL ZINC", "SS YEL ZN",
        "SS YELLOW ZINC", "SS YELLOW ZN", "SS MECH ZINC",
        "SS MECH ZN",
    ],
    "SS PLAIN": [
        "SS PLAIN", "SS PLN", "SS HDG", "SS BLACK OXIDE",
    ],
    "BRASS": [
        "BRASS ZINC", "BRASS ZN", "BRASS PLAIN", "BRASS PLN",
        "BRASS HDG", "BRASS MECH ZINC", "BRASS MECH ZN",
        "BRASS YEL ZINC", "BRASS YELLOW ZINC", "BRASS YELLOW ZN",
        "BRASS BLACK OXIDE",
    ],
    "ALLOY BLACK OXIDE": [
        "ALLOY BLACK OXIDE",
    ],
    "ALLOY ZINC": [
        "ALLOY ZINC", "ALLOY ZN", "ALLOY MECH ZINC",
        "ALLOY MECH ZN", "ALLOY YEL ZINC", "ALLOY YELLOW ZINC",
    ],
    "ALLOY PLAIN": [
        "ALLOY PLAIN", "ALLOY PLN", "ALLOY HDG",
    ],
    "HDG": [
        "STEEL HDG", "BRASS HDG", "ALLOY HDG", "SS HDG",
    ],
    "MECH ZINC": [
        "MECH ZINC", "MECH ZN",
    ],
    "YEL ZINC": [
        "YEL ZINC", "YEL ZN", "YELLOW ZINC", "YELLOW ZN",
    ],
}


def get_customer_profile(customer_id: str) -> dict:
    """Return a normalized material-preference profile for the given customer.

    Scans the customer's order history and tallies quantity-weighted hits for
    each canonical material in MATERIAL_ALIASES (a description matches a
    canonical if any of its alias strings appear as a substring).  The result
    is normalized so the dominant material scores 1.0 and all others are
    proportional to it.  Returns {} if the customer has no history or no
    aliases match.

    Example:
        {"STEEL ZINC": 1.0, "YEL ZINC": 0.239, "STEEL PLAIN": 0.224}
    """
    df = get_order_history_df()
    rows = df[df["customer_id"] == customer_id]
    if rows.empty:
        return {}

    totals: dict[str, int] = {}
    for _, row in rows.iterrows():
        desc = str(row["catalog_description"]).upper()
        qty = int(row["quantity"])
        for canonical, aliases in MATERIAL_ALIASES.items():
            if any(alias in desc for alias in aliases):
                totals[canonical] = totals.get(canonical, 0) + qty

    if not totals:
        return {}

    max_val = max(totals.values())
    return {kw: round(v / max_val, 4) for kw, v in totals.items()}


# ---------------------------------------------------------------------------
# __main__ — smoke-test every public function
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    catalog = get_catalog()
    print(f"Active catalog products: {len(catalog)}")
    print(catalog.head(3).to_string(index=False))
    print()

    history = get_order_history()
    print(f"Order history rows: {len(history)}")
    print(history.head(3).to_string(index=False))
    print()

    customers = get_customers()
    print(f"Unique customers: {len(customers)}")
    for c in customers:
        print(c)
