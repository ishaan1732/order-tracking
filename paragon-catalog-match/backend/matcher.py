from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from data import get_catalog

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDINGS_CACHE: Path = _PROJECT_ROOT / os.getenv(
    "EMBEDDINGS_CACHE", "backend/embeddings/catalog_embs.npy"
)
TOP_K: int = int(os.getenv("TOP_K", "3"))

# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------


def load_model() -> SentenceTransformer:
    """Load the sentence-transformers model named in EMBEDDING_MODEL and return it."""
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    return SentenceTransformer(EMBEDDING_MODEL)


def build_catalog_embeddings(
    model: SentenceTransformer, catalog_df: pd.DataFrame
) -> np.ndarray:
    """Embed every catalog_description and return a (num_products, embedding_dim) array."""
    descriptions = catalog_df["catalog_description"].tolist()
    n = len(descriptions)
    print(f"Computing embeddings for {n} products...")
    embeddings = model.encode(descriptions, show_progress_bar=False)
    print(f"Done. Shape: {embeddings.shape}")
    return embeddings


def load_or_build_embeddings(
    model: SentenceTransformer, catalog_df: pd.DataFrame
) -> np.ndarray:
    """Return embeddings from disk cache if available, otherwise build and cache them."""
    if EMBEDDINGS_CACHE.exists():
        embeddings = np.load(EMBEDDINGS_CACHE)
        print(f"Loaded cached embeddings from {EMBEDDINGS_CACHE}")
        return embeddings

    EMBEDDINGS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    embeddings = build_catalog_embeddings(model, catalog_df)
    np.save(EMBEDDINGS_CACHE, embeddings)
    print(f"Saved embeddings to {EMBEDDINGS_CACHE}")
    return embeddings


def search(
    query: str,
    catalog_df: pd.DataFrame,
    catalog_embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int | None = None,
) -> list[dict]:
    """Embed query, compute cosine similarity, and return the top_k best matches.

    Each result dict has keys: catalog_id, sku, description, score.
    Results are sorted descending by score (best match first).
    """
    if top_k is None:
        top_k = TOP_K

    query_emb = model.encode([query])
    scores = cosine_similarity(query_emb, catalog_embeddings)[0]
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "catalog_id": catalog_df.iloc[i]["catalog_id"],
            "sku": catalog_df.iloc[i]["sku"],
            "description": catalog_df.iloc[i]["catalog_description"],
            "score": round(float(scores[i]), 4),
        }
        for i in top_indices
    ]


# ---------------------------------------------------------------------------
# Class
# ---------------------------------------------------------------------------


class CatalogMatcher:
    """Holds the model and embeddings for the lifetime of the app.

    Instantiate once at startup in main.py — loading the model and computing
    embeddings is expensive and should not happen per-request.
    """

    def __init__(self) -> None:
        """Load model, catalog DataFrame, and embeddings (from cache or fresh)."""
        self.model = load_model()
        self.catalog_df = get_catalog()
        self.catalog_embeddings = load_or_build_embeddings(self.model, self.catalog_df)

    def search(self, query: str) -> list[dict]:
        """Return top-K matching catalog products for the given free-text query."""
        return search(query, self.catalog_df, self.catalog_embeddings, self.model)


# ---------------------------------------------------------------------------
# __main__ — smoke-test with three representative queries
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    matcher = CatalogMatcher()
    queries = ["M8 flat washer", "hex nut 1/2 inch", "SHCS 7/16 x 2-1/2"]
    for query in queries:
        print(f"\nQuery: {query}")
        for i, r in enumerate(matcher.search(query), 1):
            print(f"  {i}. {r['description']} | SKU: {r['sku']} | Score: {r['score']}")
        print("---")
