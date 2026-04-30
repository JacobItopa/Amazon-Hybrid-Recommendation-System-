import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from schemas import WarmRecommendRequest, ColdStartRequest, RecommendResponse, RecommendedItem

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("recommendation_api")

# ── Startup / Shutdown (load models once, not per-request) ───────────────────
engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logger.info("Loading recommendation engine...")
    from predictor import engine as _engine
    engine = _engine
    logger.info("Engine ready.")
    yield
    logger.info("Shutting down.")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Amazon Recommendation System API",
    description=(
        "Hybrid Recommendation API for the All_Beauty category.\n\n"
        "- **/recommend/warm** — Sequential (SASRec) recommendations for users with history.\n"
        "- **/recommend/cold** — Content-based cold-start recommendations for new items."
    ),
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Monitoring Middleware (latency + request logging) ─────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} [{duration_ms:.1f}ms]"
    )
    return response

# ── Health Check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health():
    return {"status": "ok", "model": "sasrec-v1", "category": "All_Beauty"}

# ── Warm Recommendation Endpoint ──────────────────────────────────────────────
@app.post("/recommend/warm", response_model=RecommendResponse, tags=["Recommendations"])
async def recommend_warm(request: WarmRecommendRequest):
    """
    Returns top-K item recommendations for a **warm user** (with purchase history).

    The SASRec transformer uses the user's sequential interaction history to
    predict the next item they are most likely to purchase.
    """
    try:
        recs = engine.predict_warm(request.user_id, top_k=request.top_k)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error in /recommend/warm: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

    return RecommendResponse(
        query=request.user_id,
        recommendations=[RecommendedItem(**r) for r in recs],
        model="SASRec"
    )

# ── Cold Start Endpoint ───────────────────────────────────────────────────────
@app.post("/recommend/cold", response_model=RecommendResponse, tags=["Recommendations"])
async def recommend_cold(request: ColdStartRequest):
    """
    Returns top-K **similar items** for a **new or cold-start item** (zero reviews).

    Uses Sentence Transformer text embeddings + Cosine Similarity via
    Scikit-Learn NearestNeighbors to surface the most semantically similar
    products in the catalog.
    """
    try:
        recs = engine.predict_cold(request.parent_asin, top_k=request.top_k)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Error in /recommend/cold: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

    return RecommendResponse(
        query=request.parent_asin,
        recommendations=[RecommendedItem(**r) for r in recs],
        model="ColdStartRetriever (Sentence Transformer + NearestNeighbors)"
    )
