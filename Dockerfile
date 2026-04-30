# ── Build stage ───────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────────────────
COPY src/       ./src/
COPY data/raw/meta_All_Beauty.parquet      ./data/raw/meta_All_Beauty.parquet
COPY data/processed/train.parquet          ./data/processed/train.parquet
COPY data/processed/val.parquet            ./data/processed/val.parquet
COPY data/processed/test.parquet           ./data/processed/test.parquet
COPY data/processed/text_embeddings.parquet ./data/processed/text_embeddings.parquet
COPY models/sasrec_weights.pth             ./models/sasrec_weights.pth

# ── Expose port and run ───────────────────────────────────────────────────────
EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
