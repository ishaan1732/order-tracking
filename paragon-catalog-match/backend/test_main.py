from fastapi.testclient import TestClient

from main import app

# One client for the whole module — matcher is already loaded at import time.
client = TestClient(app)


def test_health_check():
    """GET / returns 200 with status 'ok'."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_search_valid_query():
    """POST /search returns 200 with query echoed and 3 structured results."""
    response = client.post("/search", json={"query": "M8 flat washer"})
    assert response.status_code == 200
    body = response.json()
    assert "query" in body
    assert "results" in body
    results = body["results"]
    assert len(results) == 3
    for r in results:
        assert "catalog_id" in r
        assert "sku" in r
        assert "description" in r
        assert "score" in r


def test_search_empty_query():
    """POST /search with empty query returns 400."""
    response = client.post("/search", json={"query": ""})
    assert response.status_code == 400


def test_search_whitespace_query():
    """POST /search with whitespace-only query returns 400."""
    response = client.post("/search", json={"query": "   "})
    assert response.status_code == 400


def test_search_scores_between_0_and_1():
    """All result scores are floats in the range [0, 1]."""
    response = client.post("/search", json={"query": "hex bolt 3/8"})
    assert response.status_code == 200
    for r in response.json()["results"]:
        assert 0.0 <= r["score"] <= 1.0


def test_search_sorted_by_score():
    """Results are sorted descending by score — best match first."""
    response = client.post("/search", json={"query": "lock washer"})
    assert response.status_code == 200
    scores = [r["score"] for r in response.json()["results"]]
    assert scores == sorted(scores, reverse=True)


def test_customers_endpoint():
    """GET /customers returns 200 with a list of dicts having 'id' and 'name' keys."""
    response = client.get("/customers")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    for item in data:
        assert "id" in item
        assert "name" in item


def test_search_with_customer_id():
    """POST /search with customer_id accepted and ignored — still returns 3 results."""
    response = client.post(
        "/search", json={"query": "flat washer", "customer_id": "CUST-001"}
    )
    assert response.status_code == 200
    assert len(response.json()["results"]) == 3


def test_personalized_search_returns_results():
    """POST /search with customer_id returns 200 with 3 results including a score."""
    response = client.post(
        "/search", json={"query": "M8 flat washer", "customer_id": "CUST-002"}
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 3
    assert "score" in results[0]


def test_personalized_has_extra_score_fields():
    """Personalized results include non-null semantic_score and preference_score."""
    response = client.post(
        "/search", json={"query": "flat washer", "customer_id": "CUST-001"}
    )
    assert response.status_code == 200
    r = response.json()["results"][0]
    assert r["semantic_score"] is not None
    assert r["preference_score"] is not None


def test_personalized_vs_base_different_results():
    """Personalized search for CUST-002 returns a different ranked list than base search.

    Note: the #1 result is the same product in both (the stainless M8 washer is the
    top semantic AND top preference match for the pharma customer).  The ranking
    diverges at positions #2 and #3, so we compare the full SKU lists.
    """
    base_results = client.post(
        "/search", json={"query": "M8 flat washer"}
    ).json()["results"]
    personalized_results = client.post(
        "/search", json={"query": "M8 flat washer", "customer_id": "CUST-002"}
    ).json()["results"]
    base_skus = [r["sku"] for r in base_results]
    personalized_skus = [r["sku"] for r in personalized_results]
    assert base_skus != personalized_skus
