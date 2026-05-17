import numpy as np
import pytest

from matcher import TOP_K, CatalogMatcher, compute_preference_score, extract_material_keywords

# Instantiate once — loading the model and embeddings is expensive.
_matcher = CatalogMatcher()


def test_model_loads():
    """The sentence-transformers model is loaded and is not None."""
    assert _matcher.model is not None


def test_embeddings_shape():
    """Embeddings are a 2D array with one row per active catalog product."""
    emb = _matcher.catalog_embeddings
    assert isinstance(emb, np.ndarray)
    assert emb.ndim == 2
    assert emb.shape[0] == len(_matcher.catalog_df)
    assert emb.shape[1] > 0


def test_search_returns_list():
    """search returns a list of exactly TOP_K results."""
    results = _matcher.search("M8 flat washer")
    assert isinstance(results, list)
    assert len(results) == TOP_K


def test_search_result_structure():
    """Each result dict has the required keys and score is a float in [0, 1]."""
    results = _matcher.search("hex nut")
    for r in results:
        assert {"catalog_id", "sku", "description", "score"}.issubset(r.keys())
        assert isinstance(r["score"], float)
        assert 0.0 <= r["score"] <= 1.0


def test_search_sorted_by_score():
    """Results are sorted descending by score — best match is first."""
    results = _matcher.search("lock washer 5/8")
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_empty_query():
    """Empty query string returns a list of TOP_K results without raising."""
    results = _matcher.search("")
    assert isinstance(results, list)
    assert len(results) == TOP_K


# ---------------------------------------------------------------------------
# extract_material_keywords
# ---------------------------------------------------------------------------


def test_extract_keywords_stainless():
    """Stainless-steel description yields both 18-8 SS and SS PLAIN keywords."""
    result = extract_material_keywords("M8-1.25 FLAT WASHER ISO 7380 18-8 SS PLAIN")
    assert "18-8 SS" in result
    assert "SS PLAIN" in result


def test_extract_keywords_steel_zinc():
    """Description containing STEEL ZINC yields that keyword."""
    result = extract_material_keywords("M8-1.25 FLAT WASHER STEEL ZINC")
    assert "STEEL ZINC" in result


def test_extract_keywords_none():
    """Description with no matching keywords returns an empty list."""
    result = extract_material_keywords("M8 FLAT WASHER")
    assert isinstance(result, list)
    assert len(result) == 0


# ---------------------------------------------------------------------------
# compute_preference_score
# ---------------------------------------------------------------------------


def test_preference_score_strong_match():
    """Description whose keywords all appear in the profile scores above 0.8."""
    profile = {"18-8 SS": 1.0, "SS PLAIN": 0.95}
    score = compute_preference_score(
        "M8-1.25 FLAT WASHER ISO 7380 18-8 SS PLAIN", profile
    )
    assert score > 0.8


def test_preference_score_no_match():
    """Description keywords absent from profile return 0.0."""
    profile = {"18-8 SS": 1.0, "PLAIN": 0.95}
    score = compute_preference_score("M8-1.25 FLAT WASHER STEEL ZINC", profile)
    assert score == 0.0


def test_preference_score_empty_profile():
    """Empty customer profile always returns 0.0."""
    score = compute_preference_score("M8-1.25 FLAT WASHER STEEL ZINC", {})
    assert score == 0.0


# ---------------------------------------------------------------------------
# CatalogMatcher.search_personalized
# ---------------------------------------------------------------------------


def test_personalized_search_changes_ranking():
    """Pharma customer (CUST-002) gets a stainless result first; dict differs from base."""
    base = _matcher.search("M8 flat washer")
    personalized = _matcher.search_personalized("M8 flat washer", "CUST-002")
    assert "18-8 SS" in personalized[0]["description"]
    assert base[0] != personalized[0]


def test_personalized_search_has_score_fields():
    """Personalized results carry score, semantic_score, and preference_score."""
    results = _matcher.search_personalized("hex nut", "CUST-001")
    for r in results:
        assert {"score", "semantic_score", "preference_score"}.issubset(r.keys())


def test_personalized_unknown_customer_fallback():
    """Unknown customer falls back to base search: 3 results each with a score key."""
    results = _matcher.search_personalized("M8 flat washer", "CUST-999")
    assert isinstance(results, list)
    assert len(results) == 3
    for r in results:
        assert "score" in r
