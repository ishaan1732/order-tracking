# Paragon Catalog Match

A web app that lets a user find the right industrial product from a 955-item catalog by describing what they want in natural language. Built for the Paragon FDE take-home challenge. Includes a base challenge (semantic search) and stretch challenge (customer personalization using order history).

## Tech Stack

Backend: Python, FastAPI, uvicorn  
ML: sentence-transformers (all-MiniLM-L6-v2), numpy, scikit-learn  
Data: pandas  
Frontend: vanilla HTML/CSS/JS, no frameworks

---

## Project Structure

```
paragon-catalog-match/
├── backend/
│   ├── main.py          # FastAPI routes
│   ├── matcher.py       # Embedding + VSS + personalization logic
│   ├── data.py          # CSV loading and customer profiles
│   ├── embeddings/      # Cached catalog embeddings (auto-generated)
│   ├── data/            # catalog.csv and order_history.csv
│   ├── test_data.py
│   ├── test_matcher.py
│   └── test_main.py
└── frontend/
    └── index.html
```

---

## Setup and Running

### Prerequisites

- Python 3.11+
- Git

### Steps

**Step 1 — Clone the repo**
```
git clone [repo url]
cd paragon-catalog-match
```

**Step 2 — Create virtual environment and install dependencies**
```
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Step 3 — Add data files**

Place `catalog.csv` and `order_history.csv` in `backend/data/`. Data files are not included in the repo.

**Step 4 — Start the server**
```
cd backend
python main.py
```

**Step 5 — Open the app**

Open `frontend/index.html` in your browser. The first run will download the embedding model (~90MB) and compute catalog embeddings (~15 seconds). Subsequent runs load from cache and start instantly.

---

## Running Tests

```
cd backend
pytest test_data.py test_matcher.py test_main.py -v
```

## API

**POST /search**
```
Request:  {"query": "M8 flat washer", "customer_id": "CUST-001"}
Response: {
  "query": "M8 flat washer",
  "results": [{
    "catalog_id": "CAT-0001",
    "sku": "PXWASH...",
    "description": "M8-1.25 FLAT WASHER STEEL ZINC",
    "score": 0.84,
    "semantic_score": 0.68,
    "preference_score": 1.0
  }]
}
```

**GET /customers**
```
Response: [{"id": "CUST-001", "name": "Midwest Industrial Supply"}]
```

Interactive API docs available at http://127.0.0.1:8000/docs
