from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from data import MATERIAL_ALIASES, get_catalog, get_customer_profile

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

    seen: set[str] = set()
    results = []
    for i in top_indices:
        sku = catalog_df.iloc[i]["sku"]
        if sku in seen:
            continue
        seen.add(sku)
        results.append({
            "catalog_id": catalog_df.iloc[i]["catalog_id"],
            "sku": sku,
            "description": catalog_df.iloc[i]["catalog_description"],
            "score": round(float(scores[i]), 4),
        })
    return results


# ---------------------------------------------------------------------------
# Material keyword helpers
# ---------------------------------------------------------------------------


def extract_material_keywords(description: str) -> list[str]:
    """Return the canonical material names whose aliases appear in the description.

    Converts the description to uppercase, then checks each canonical key in
    MATERIAL_ALIASES: a canonical matches when any of its alias strings is found
    as a substring.  A description can match multiple canonicals.

    Example:
        "M8-1.25 FLAT WASHER ISO 7380 18-8 SS PLAIN" → ["18-8 SS", "SS PLAIN"]
        "3/8-16 X 1-1/2 HX HD LAG SCR STEEL HDG"     → ["STEEL PLAIN", "HDG"]
    """
    upper = description.upper()
    return [
        canonical
        for canonical, aliases in MATERIAL_ALIASES.items()
        if any(alias in upper for alias in aliases)
    ]


def compute_preference_score(description: str, customer_profile: dict) -> float:
    """Score how well a catalog description matches a customer's material preferences.

    Averages the profile weights of every material keyword found in the
    description.  Keywords absent from the profile contribute 0.0 to the
    average.  Returns 0.0 when the profile is empty or no keywords match.

    Example:
        description = "M8-1.25 FLAT WASHER ISO 7380 18-8 SS PLAIN"
        profile     = {"18-8 SS": 1.0, "PLAIN": 0.95}
        → (1.0 + 0.95) / 2 = 0.975
    """
    if not customer_profile:
        return 0.0

    keywords_found = extract_material_keywords(description)
    if not keywords_found:
        return 0.0

    total = sum(customer_profile.get(kw, 0.0) for kw in keywords_found)
    return total / len(keywords_found)


# ---------------------------------------------------------------------------
# Debug helper
# ---------------------------------------------------------------------------


def debug_customer_profile(customer_id: str) -> None:
    """Print a customer's material profile and test keyword extraction on a sample description.

    For debugging only — not called in production.
    """
    profile = get_customer_profile(customer_id)
    print(f"{customer_id} profile: {profile}")
    sample = "M8-1.25 FLAT WASHER STEEL ZINC"
    found  = extract_material_keywords(sample)
    print(f"  keywords in '{sample}': {found}")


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

    def search_personalized(self, query: str, customer_id: str) -> list[dict]:
        """Semantic search re-ranked by customer material preference.

        Fetches the top 25 semantic candidates, applies a semantic threshold
        gate (0.65, falling back to 0.55 if fewer than 3 survive), then blends
        each surviving result's semantic score with a material-preference score
        (50 % semantic + 50 % preference) and returns the top 3 by blended score.

        Falls back to regular search when the customer has no history.

        Each returned dict has keys:
            catalog_id, sku, description,
            score (blended), semantic_score, preference_score
        """
        profile = get_customer_profile(customer_id)
        if not profile:
            return self.search(query)

        candidates = search(
            query, self.catalog_df, self.catalog_embeddings, self.model, top_k=40
        )

        seen: set[str] = set()
        deduped = []
        for r in candidates:
            if r["sku"] not in seen:
                seen.add(r["sku"])
                deduped.append(r)
        candidates = deduped

        threshold = 0.60
        filtered = [r for r in candidates if r["score"] >= threshold]
        if len(filtered) < 3:
            threshold = 0.55
            filtered = [r for r in candidates if r["score"] >= threshold]

        # Build results with blended scores
        results = []
        for r in filtered:
            semantic_score = r["score"]
            pref_score = compute_preference_score(r["description"], profile)
            blended = round(0.5 * semantic_score + 0.5 * pref_score, 4)
            results.append({
                "catalog_id": r["catalog_id"],
                "sku": r["sku"],
                "description": r["description"],
                "score": blended,
                "semantic_score": semantic_score,
                "preference_score": round(pref_score, 4),
            })

        # Check if personalization has any signal at all
        max_pref = max(r["preference_score"] for r in results) if results else 0

        if max_pref == 0:
            # No candidate matched customer materials at all
            # Reset scores to pure semantic so selecting a customer
            # never penalizes the user
            for r in results:
                r["score"] = r["semantic_score"]

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:3]


# ---------------------------------------------------------------------------
# __main__ — smoke-test with three representative queries
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 64)
    print("Customer profile debug")
    print("=" * 64)
    for _cid in ["CUST-001", "CUST-002", "CUST-003", "CUST-004"]:
        debug_customer_profile(_cid)
    print()

    print("=== KEYWORD EXTRACTION TEST ===")
    test_cases = [
        "5/8-11 LOCK WASHER ASTM A307 ALLOY BLACK OXIDE",
        "M8-1.25 FLAT WASHER STEEL ZINC",
        "M16-2.0 FLAT WASHER ISO 7380 18-8 SS PLAIN",
        "M8-1.25 FLAT WASHER STEEL YELLOW ZINC",
        "3/8-16 X 1-1/2 HX HD LAG SCR STEEL HDG",
        "M4-0.7 X 16MM THREADED ROD DIN 933 BRASS MECH ZINC",
    ]
    for t in test_cases:
        keywords = extract_material_keywords(t)
        print(f"  {t}")
        print(f"  → {keywords}")
        print()

    print("=== PREFERENCE SCORE TEST ===")
    profile_cust4 = {"ALLOY BLACK OXIDE": 1.0}
    profile_cust1 = {"STEEL ZINC": 1.0, "YEL ZINC": 0.239}

    desc_alloy = "5/8-11 LOCK WASHER ASTM A307 ALLOY BLACK OXIDE"
    desc_steel = "M8-1.25 FLAT WASHER STEEL ZINC"
    desc_ss    = "M8-1.25 FLAT WASHER ISO 7380 18-8 SS PLAIN"

    print(f"CUST-004 profile vs ALLOY desc: "
          f"{compute_preference_score(desc_alloy, profile_cust4)}")
    print(f"  Expected: ~1.0")

    print(f"CUST-001 profile vs STEEL ZINC desc: "
          f"{compute_preference_score(desc_steel, profile_cust1)}")
    print(f"  Expected: ~1.0")

    print(f"CUST-004 profile vs STEEL ZINC desc: "
          f"{compute_preference_score(desc_steel, profile_cust4)}")
    print(f"  Expected: 0.0")
    print()

    matcher = CatalogMatcher()
    queries = ["M8 flat washer", "hex nut 1/2 inch", "SHCS 7/16 x 2-1/2"]
    for query in queries:
        print(f"\nQuery: {query}")
        for i, r in enumerate(matcher.search(query), 1):
            print(f"  {i}. {r['description']} | SKU: {r['sku']} | Score: {r['score']}")
        print("---")

    print("\n" + "=" * 64)
    print("Personalized search — same query, different customers")
    print("=" * 64)
    personalized_cases = [
        ("M8 flat washer", "CUST-001"),
        ("M8 flat washer", "CUST-002"),
        ("M8 flat washer", "CUST-003"),
        ("M8 flat washer", "CUST-004"),
    ]
    for query, customer_id in personalized_cases:
        print(f"\nCustomer: {customer_id}")
        for i, r in enumerate(matcher.search_personalized(query, customer_id), 1):
            print(
                f"  {i}. {r['description']} | Score: {r['score']}"
                f" | Semantic: {r['semantic_score']} | Preference: {r['preference_score']}"
            )
        print("---")
