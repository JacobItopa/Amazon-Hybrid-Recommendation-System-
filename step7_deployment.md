# Step 7: Model Deployment (MLOps)

**Project:** Amazon Hybrid Recommendation System  
**Category:** All_Beauty  
**Status:** ✅ Completed

---

## 1. Goal Description

The objective of Step 7 was to package the trained models into a production-ready, self-contained REST API service that any application can call to receive recommendations.

---

## 2. Architecture Overview

```
                        ┌─────────────────────────────┐
                        │       FastAPI Service         │
                        │    (src/api/main.py)          │
                        │                              │
  ┌──────────────────┐  │   POST /recommend/warm       │
  │  Client Request  │──►   POST /recommend/cold       │
  └──────────────────┘  │   GET  /health               │
                        └────────┬────────────────┬───┘
                                 │                │
                    ┌────────────▼─┐      ┌───────▼───────────┐
                    │  SASRec      │      │  ColdStartRetriever│
                    │  (PyTorch)   │      │  (sklearn NNs)     │
                    └──────────────┘      └───────────────────┘
```

---

## 3. Actions Taken

### Action 1: API Schemas (`src/api/schemas.py`)
- **What we did:** Created Pydantic models to strictly validate incoming requests and outgoing responses, ensuring type safety and automatic API documentation generation.
- **Why:** Pydantic's strict typing prevents malformed data from ever reaching the models. FastAPI auto-generates Swagger UI from these schemas.

### Action 2: Prediction Engine (`src/api/predictor.py`)
- **What we did:** Built a `RecommendationEngine` singleton class that loads all assets (SASRec weights, embeddings, metadata, and mappings) **once at startup** — not per-request.
- **Why:** Loading a PyTorch model and 112k embeddings on every request would take seconds and be totally unusable in production. Loading once at startup makes each subsequent request respond in milliseconds.

### Action 3: FastAPI Service (`src/api/main.py`)
- **What we did:** Created the production API with two primary endpoints:
    - `POST /recommend/warm` — sequential SASRec recommendations for known users.
    - `POST /recommend/cold` — content-based retrieval for new/cold items.
    - `GET /health` — health check endpoint for Docker and load balancers.
- **Monitoring Middleware:** Added an HTTP middleware that logs the method, path, response code, and **latency in milliseconds** for every single request.

### Action 4: Dockerfile & Docker Compose
- **`Dockerfile`:** Packages the entire service (API code, model weights, embeddings) into a portable Python 3.11 container.
- **`docker-compose.yml`:** Mounts the `data/` and `models/` directories as volumes so model weights can be swapped without rebuilding the entire image.

---

## 4. Running Locally

### Option A: Direct (no Docker)
```bash
# From project root
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### Option B: Docker Compose
```bash
docker-compose up --build
```

### API Documentation
Once running, open your browser to:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

### Example cURL Requests
```bash
# Warm recommendation
curl -X POST http://localhost:8000/recommend/warm \
     -H "Content-Type: application/json" \
     -d '{"user_id": "A1XXXXXXXXXXX", "top_k": 10}'

# Cold start recommendation
curl -X POST http://localhost:8000/recommend/cold \
     -H "Content-Type: application/json" \
     -d '{"parent_asin": "B000XXXXXX", "top_k": 5}'
```

---

## 5. Cloud Deployment (Google Cloud Run)

To deploy on Google Cloud Run:
```bash
# Build and push image
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/recsys-api

# Deploy
gcloud run deploy recsys-api \
    --image gcr.io/YOUR_PROJECT_ID/recsys-api \
    --platform managed \
    --allow-unauthenticated \
    --memory 4Gi \
    --port 8000
```
