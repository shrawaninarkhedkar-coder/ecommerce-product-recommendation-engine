# E-Commerce Product Recommendation Engine

An end-to-end hybrid product recommendation system that ingests user interaction logs (`view`, `cart`, `purchase`) and product catalog metadata, builds a feature store, generates multi-source candidates (Item-Item Co-occurrence, TF-IDF + FAISS ANN, Category Popularity), ranks them with LightGBM LambdaMART (with automatic scikit-learn fallback on environments without LightGBM wheels), applies MMR diversity & exploration controls (`ε-greedy` / Thompson Sampling), and serves real-time recommendations via FastAPI + React.

## Architecture

```
Events (CSV/Live API) + Catalog (items.csv)
   │
   ▼
[1. Ingest & Validation] ──► Time-based 80/10/10 splits (train / val / test Parquet)
   │
   ▼
[2. Feature Store]       ──► User & Item implicit-feedback aggregates (Parquet + SQLite)
   │
   ▼
[3. Candidate Gen]       ──► Co-occurrence + TF-IDF/FAISS ANN + Popularity fallback
   │
   ▼
[4. ML Ranker]           ──► Pointwise/Grouped Ranker (LightGBM LambdaMART / HistGB)
   │
   ▼
[5. Post-Processing]     ──► MMR Diversity, Category/Brand caps, ε-greedy & Thompson Sampling
   │
   ▼
[6. Serving & UI]        ──► FastAPI (/recommend, /events, /metrics) + React Demo UI
```

## Quick Start

### 1. Backend & ML Pipeline

```bash
pip install -r requirements.txt

# Run the end-to-end pipeline (data gen -> splits -> feature store -> candidates -> ranker -> eval)
python -m recsys.pipeline

# Start the FastAPI server
uvicorn backend.app:app --reload --port 8000
```

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` (API requests to `/api/*` and `/recommend` are proxied to `http://localhost:8000`).

### 3. Tests

```bash
pytest -v
```

## API Endpoints

- `GET /recommend?user_id=U001&recent_item=ITEM_0001&k=12&explore=0.1&use_case=home`
- `POST /events` — record live `view`, `cart`, or `purchase` interaction
- `GET /items` — list/search catalog items
- `GET /users` — list sample user profiles (including cold-start user)
- `GET /metrics` — offline evaluation (`Recall@K`, `Precision@K`, `MAP@K`, `NDCG@K`) and A/B bandit simulation results
