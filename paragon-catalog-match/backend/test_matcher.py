import numpy as np
import pytest

from matcher import TOP_K, CatalogMatcher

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
