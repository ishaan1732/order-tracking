from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from data import get_customers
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
        if body.customer_id and body.customer_id.strip():
            raw = matcher.search_personalized(body.query, body.customer_id)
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
