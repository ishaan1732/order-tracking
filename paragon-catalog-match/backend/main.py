from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from data import get_catalog_item_by_sku, get_customers, get_order_history
from matcher import CatalogMatcher

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

HOST: str = os.getenv("HOST", "127.0.0.1")
PORT: int = int(os.getenv("PORT", "8000"))

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    query: str
    customer_id: Optional[str] = None


class SearchResult(BaseModel):
    catalog_id: str
    sku: str
    description: str
    score: float
    semantic_score: Optional[float] = None
    preference_score: Optional[float] = None
    from_history: Optional[bool] = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Paragon Catalog Matcher",
    description="Find the right product from a natural language description",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_REORDER_PHRASES = frozenset([
    "same as last time", "usual", "last order", "last time", "same washers",
])

# Instantiated once at startup — loading the model and embeddings is expensive.
matcher = CatalogMatcher()
print("Paragon Catalog Matcher ready")

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/")
def health_check():
    """Return a simple health-check payload so the frontend can verify the API is up."""
    return {"status": "ok", "message": "Paragon Catalog Matcher"}


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest):
    """Embed the query and return the top-K most similar catalog products.

    Rejects blank or whitespace-only queries with HTTP 400.
    All unexpected errors are caught and returned as HTTP 500.
    """
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        customer_id = body.customer_id.strip() if body.customer_id else ""
        q_lower = body.query.strip().lower()

        if customer_id and any(phrase in q_lower for phrase in _REORDER_PHRASES):
            # Derive product type by removing the trigger phrase (longest match first)
            matched = next(
                (p for p in sorted(_REORDER_PHRASES, key=len, reverse=True) if p in q_lower),
                None,
            )
            residual = q_lower.replace(matched, "").strip() if matched else ""
            product_type: Optional[str] = residual if residual else None

            history_df = get_order_history()
            rows = history_df[history_df["customer_id"] == customer_id].sort_values(
                "order_date", ascending=False
            )

            if product_type is not None:
                mask = rows["catalog_description"].str.upper().str.contains(
                    product_type.upper(), regex=False, na=False
                )
                rows = rows[mask]

            seen: set[str] = set()
            history_results = []
            for _, row in rows.iterrows():
                sku = str(row["sku"])
                if sku in seen:
                    continue
                seen.add(sku)
                item = get_catalog_item_by_sku(sku)
                history_results.append({
                    "catalog_id": item.catalog_id if item else "",
                    "sku": sku,
                    "description": item.description if item else str(row["catalog_description"]),
                    "score": 1.0,
                    "semantic_score": None,
                    "preference_score": None,
                    "from_history": True,
                })
                if len(history_results) == 3:
                    break

            remaining_slots = 3 - len(history_results)
            if remaining_slots > 0:
                fill_query = product_type if product_type else body.query
                semantic_results = matcher.search_personalized(fill_query, customer_id)
                if not semantic_results:
                    semantic_results = matcher.search(fill_query)
                history_skus = {r["sku"] for r in history_results}
                semantic_fill = [
                    r for r in semantic_results if r["sku"] not in history_skus
                ][:remaining_slots]
                final_results = history_results + semantic_fill
            else:
                semantic_fill = []
                final_results = history_results[:3]

            raw = final_results
        elif customer_id:
            raw = matcher.search_personalized(body.query, customer_id)
        else:
            raw = matcher.search(body.query)

        results = [SearchResult(**r) for r in raw]
        return SearchResponse(query=body.query, results=results)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/customers")
def customers():
    """Return the list of known customers to populate the frontend dropdown."""
    return get_customers()


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)
