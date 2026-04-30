# 🛍️ Amazon Hybrid Recommendation System

> **An end-to-end Machine Learning project** — from raw data acquisition through to a containerised REST API — solving both **personalised sequential recommendation** and **cold-start item discovery** for the Amazon All_Beauty product category.

---

## 📋 Table of Contents

- [What Is This Project?](#what-is-this-project)
- [The Story: How This System Works in the Real World](#the-story-how-this-system-works-in-the-real-world)
- [Why Is This End-to-End ML?](#why-is-this-end-to-end-ml)
- [System Architecture](#system-architecture)
- [Model & Embeddings Logic](#model--embeddings-logic)
- [What We Achieved](#what-we-achieved)
- [Testing Strategy (Unit & Integration)](#testing-strategy-unit--integration)
- [Project Documentation Map](#project-documentation-map)
- [Project Structure](#project-structure)
- [Key Findings](#key-findings)
- [Challenges Encountered](#challenges-encountered)
- [How the API Works](#how-the-api-works)
- [Replication Guide](#replication-guide)
- [Future Work](#future-work)

---

## What Is This Project?

This project builds a **Hybrid Recommendation System** for Amazon's `All_Beauty` product category using the [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) dataset. It solves two distinct recommendation problems with two distinct models:

| Problem | Model | Technique |
|---------|-------|-----------|
| **Warm User** — User has a purchase history | **SASRec** | Self-Attentive Sequential Recommendation (Transformer) |
| **Cold Start** — Brand new item, zero reviews | **Content Retriever** | Sentence Transformer Embeddings + Cosine Similarity |

The two models are unified into a single **FastAPI REST service**, containerised with **Docker**, and supported by a full **monitoring and retraining strategy**.

---

## 📖 The Story: How This System Works in the Real World

To understand the value of this system, imagine a high-end beauty boutique named **"Amazon Beauty"**. Our recommendation system acts as the most knowledgeable shop assistant in that store.

### Scenario A: The Regular Customer (The "Warm" User)
Meet **Sarah**. Sarah has visited the store five times. First, she bought a facial cleanser, then a toner, then a vitamin C serum.
*   **The System's Logic:** Our **SASRec Transformer** (the "Sequential Brain") analyzes Sarah's specific journey. It doesn't just see a list of products; it sees a *progression*. It understands that after a serum, a customer is likely looking for a moisturizer or a night cream to "seal in" the treatment.
*   **The Result:** When Sarah logs in, the system says: *"Since you just finished your serum routine, you'll love these top-rated night creams."* It predicts her **next move** with 48% higher accuracy than a random guess.

### Scenario B: The "Just Arrived" Product (The "Cold Start" Challenge)
Now, imagine a small indie brand just delivered a brand-new **"Organic Hibiscus Face Oil"** to the store. This product has **zero reviews** and **zero sales**. In a traditional store, this product would sit on a bottom shelf, invisible, because "nobody has bought it yet."
*   **The System's Logic:** Our **Cold Start Retriever** (the "Semantic Eye") doesn't wait for sales data. It "reads" the product's label and description. It understands that "Hibiscus Oil" is semantically similar to "Rosehip Oil" and "Hydrating Serums."
*   **The Result:** Even though the product is brand new, the system immediately starts recommending it to customers who are currently looking at other high-end face oils. It creates **instant visibility** for new inventory, ensuring no product is left behind just because it's new.

### Why Management Cares
1.  **Increased Revenue:** By predicting what a customer wants *next*, we increase the average order value and conversion rate.
2.  **Inventory Liquidity:** We solve the "dead stock" problem by ensuring new and niche products are matched with the right buyers from day one.
3.  **Customer Loyalty:** Personalization makes the shopping experience feel "tailor-made," reducing churn and increasing the Lifetime Value (LTV) of the customer.

---

## Why Is This End-to-End ML?

Most tutorials stop at training a model. This project covers every stage of the full ML lifecycle as defined in [`ml_project_steps.md`](ml_project_steps.md):

```
Problem Definition  →  Data Collection  →  EDA  →  Preprocessing
      ↓                                                    ↓
  Monitoring   ←  Deployment (Docker)  ←  Evaluation  ←  Model Training
```

Every step produced working code, a documentation file, and (where applicable) an interactive Jupyter Notebook — not just theory.

---

## System Architecture

![System Architecture](docs/images/system_architecture.png)

The system has two parallel inference paths that converge at the FastAPI layer:

- **Warm Path:** A user's purchase history (sequence of item IDs) is passed through the SASRec Transformer. The model uses self-attention across the sequence to score all catalog items and return the top-K most likely next purchases.
- **Cold Start Path:** A new item's `title` + `description` text is encoded into a 384-dimensional vector by the Sentence Transformer. `scikit-learn` NearestNeighbors retrieves the top-K most semantically similar existing items in milliseconds.

---

## Model & Embeddings Logic

### 1. Sequential Modeling (SASRec)
We implemented the **SASRec** (Self-Attentive Sequential Recommendation) architecture in PyTorch. Unlike standard collaborative filtering, SASRec models the *temporal* relationship between purchases. It uses Multi-Head Attention to identify which previous items in a user's history are most relevant to predicting the next one.

### 2. Semantic Embeddings (Sentence Transformers)
For the cold-start problem, we used the `all-MiniLM-L6-v2` model from the **Sentence Transformers** library.
- **Input:** We concatenated product `title` and `description` for each of the 112,590 items.
- **Output:** A dense **384-dimensional embedding** per item.
- **Advantage:** These embeddings capture the semantic meaning of the product. Two "anti-aging serums" will have high cosine similarity in this vector space even if they share no exact keywords, allowing the system to recommend similar products to a brand-new item instantly.

---

## What We Achieved

| Metric | Value |
|--------|-------|
| Dataset | 701,528 reviews across 112,590 Beauty products |
| Filtered dataset (5-core) | 1,620 users, 14,984 interactions |
| SASRec HitRate@10 | **14.63%** |
| SASRec NDCG@10 | **0.0704** |
| Random baseline HitRate@10 | 9.90% |
| **Relative lift over random** | **+48%** |
| Cold-start coverage | 112,590 items (100% of catalog) |
| API response time | < 100ms (warm), < 50ms (cold) |

---

## Testing Strategy (Unit & Integration)

To ensure production reliability, we implemented a comprehensive test suite using `pytest` and `pytest-asyncio`.

### 1. Unit Testing
We focused on the core logic components:
- **Model Shapes:** Verified that the SASRec transformer handles various batch sizes and sequence lengths, outputting correctly shaped tensors.
- **Padding Stability:** Verified that our custom additive padding mask correctly zeroes out padding positions to prevent `NaN` gradients.
- **Dataset Logic:** Verified that the custom PyTorch `Dataset` correctly shifts targets for sequential prediction and performs negative sampling.

### 2. Integration Testing
We tested how components work together:
- **Retrieval Pipeline:** Verified that the `ColdStartRetriever` can successfully load a synthetic embedding index and perform a K-Nearest Neighbors search.
- **FastAPI Endpoints:** Used `httpx` to test the REST API. We mocked the model engine to verify that `/health`, `/recommend/warm`, and `/recommend/cold` return valid JSON schemas with the correct status codes.

### 3. CI/CD Integration
These tests are automatically executed on every code push via **GitHub Actions** (`.github/workflows/ci.yml`), ensuring that no changes break the core recommendation logic.

---

## Project Documentation Map

Each step of the ML lifecycle has its own dedicated markdown file. Read them in order to understand the complete thought process behind every decision:

| File | Step | What It Covers |
|------|------|----------------|
| [`ml_project_steps.md`](ml_project_steps.md) | Overview | The 8-step ML lifecycle framework this project follows |
| [`step1_problem_definition.md`](step1_problem_definition.md) | Step 1 | Business objective, success metrics, ML task framing, feasibility assessment |
| [`step2_data_collection.md`](step2_data_collection.md) | Step 2 | Data source identification, extraction strategy, data governance & compliance |
| [`step3_eda.md`](step3_eda.md) | Step 3 | Exploratory analysis findings — user sparsity, metadata completeness, cold-start implications |
| [`step4_preprocessing.md`](step4_preprocessing.md) | Step 4 | 5-core filtering, Leave-One-Out splits, text embedding generation |
| [`step5_model_implementation.md`](step5_model_implementation.md) | Step 5 | SASRec architecture, PyTorch dataset design, cold-start retriever implementation |
| [`step6_evaluation.md`](step6_evaluation.md) | Step 6 | HitRate@10, NDCG@10 results, debugging NaN losses, end-to-end demo |
| [`step7_deployment.md`](step7_deployment.md) | Step 7 | FastAPI service, Docker packaging, Cloud Run deployment instructions |
| [`step8_monitoring.md`](step8_monitoring.md) | Step 8 | Data drift, concept drift, system metrics, automated retraining strategy |

---

## Project Structure

```
Recommendation_systems/
│
├── .github/workflows/               # GitHub Actions (CI & Retraining)
│   ├── ci.yml                       # Automated testing & linting
│   └── retrain.yml                  # Weekly model retraining
│
├── data/
│   ├── raw/                         # Downloaded parquet files
│   │   ├── reviews_All_Beauty.parquet
│   │   └── meta_All_Beauty.parquet
│   └── processed/                   # Filtered & split datasets
│       ├── train.parquet
│       ├── val.parquet
│       ├── test.parquet
│       └── text_embeddings.parquet  # 384-dim Sentence Transformer vectors
│
├── models/
│   └── sasrec_weights.pth           # Trained SASRec weights
│
├── notebooks/
│   ├── 01-eda-all-beauty.ipynb      # Step 3: Exploratory analysis
│   ├── 02-preprocessing.ipynb       # Step 4: Feature engineering demo
│   └── 03-evaluation.ipynb          # Step 6: End-to-end pipeline demo
│
├── src/
│   ├── data/
│   │   ├── download_data.py         # HuggingFace dataset downloader
│   │   ├── make_dataset.py          # 5-core filter + train/val/test split
│   │   └── dataset.py               # PyTorch Dataset with negative sampling
│   ├── features/
│   │   ├── build_text_features.py   # Sentence Transformer text embeddings
│   │   └── build_image_features.py  # CLIP visual embeddings (optional)
│   ├── models/
│   │   ├── sasrec.py                # SASRec Transformer architecture
│   │   ├── train.py                 # Training loop (BCE loss + Adam)
│   │   ├── evaluate.py              # HitRate@10 / NDCG@10 evaluation
│   │   └── retrieval.py             # Cold-start NearestNeighbors retriever
│   └── api/
│       ├── main.py                  # FastAPI application
│       ├── predictor.py             # Model loading singleton
│       └── schemas.py               # Pydantic request/response types
│
├── tests/                           # Pytest suite
│   ├── conftest.py                  # Synthetic data fixtures
│   ├── unit/                        # Component-level tests
│   └── integration/                 # API & Pipeline tests
│
├── docs/images/                     # Architecture diagrams
├── Dockerfile                       # Container definition
├── docker-compose.yml               # One-command local deployment
├── pyproject.toml                   # Editable package install config
├── requirements.txt                 # Pinned dependencies
└── step*.md                         # Step-by-step documentation
```

---

## Key Findings

### 1. Extreme User Sparsity (The Cold Start Problem in Real Life)
Out of **631,986 unique users**, only **1,620** (0.26%) had 5 or more interactions. The average user left just **1.11 reviews** total. This is not a flaw in the dataset — it is an accurate reflection of real e-commerce behavior and the fundamental challenge that cold-start systems must address.

> **Implication:** No purely collaborative filtering model could serve 99.74% of users. The Content-Based Cold Start module is not a nice-to-have — it is essential for production viability.

### 2. Rich Item Metadata (The Cold Start Solution)
Despite user sparsity, **100% of the 112,590 items** had complete `title` and `description` fields. This is why a text-embedding approach is so powerful here — we can immediately embed any new product without needing a single review.

### 3. Sequence Length vs. Model Capacity Trade-off
With only 8-9 interactions per user (even in the 5-core set), the sequential patterns are noisy. The SASRec model still beat random chance by **+48%** (14.63% vs 9.90%), validating the transformer architecture even on a thin dataset. A larger dataset (e.g. Electronics) would yield substantially higher metrics.

---

## Challenges Encountered

### 🔴 Challenge 1: NaN Loss During SASRec Training
**Problem:** The training loop produced `loss = NaN` from epoch 1, even after adding gradient clipping.

**Root Cause:** PyTorch's `MultiheadAttention` was receiving a `bool` `key_padding_mask` alongside a `float` additive `attn_mask`. This type mismatch caused rows corresponding to all-padding positions to have all-`-inf` attention logits, making `softmax(-inf, ...) = NaN`.

**Fix:** Removed `key_padding_mask` entirely. Instead, we multiply the sequence embeddings by a float `pad_mask` tensor before and after every attention block, zeroing out padding positions without creating conflicting mask types.

### 🟡 Challenge 2: Module Not Found in Notebooks
**Problem:** Jupyter notebooks couldn't resolve bare imports like `from dataset import ...` because the IDE and kernel had different `sys.path` states.

**Fix:** Installed the project as an editable package (`pip install -e .` with `pyproject.toml`) and switched all imports to proper `from src.data.dataset import ...` style. This works identically in Jupyter, the IDE, and the Docker container.

### 🟡 Challenge 3: Dataset Size vs. Local Compute
**Problem:** The original plan was to use the `Electronics` category (>10GB), which was impractical for local CPU training.

**Fix:** Pivoted to `All_Beauty` (~327MB). This preserved all architectural requirements while remaining fully trainable on a local CPU in under 2 minutes per epoch.

### 🟡 Challenge 4: Image Embedding Compute Cost
**Problem:** Generating CLIP visual embeddings for 112,590 products requires downloading each image from Amazon's CDN, which would take hours on a home connection.

**Fix:** Kept the `build_image_features.py` script as an optional, ready-to-run component and proceeded with text-only embeddings, which alone deliver excellent cold-start coverage.

---

## How the API Works

![API Flow](docs/images/api_flow.png)

### Running the API

**Option A — Direct (fastest)**
```bash
# From the project root
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

**Option B — Docker Compose (production-ready)**
```bash
docker-compose up --build
```

Once running, open **http://localhost:8000/docs** for the interactive Swagger UI.

---

### Endpoint 1: `POST /recommend/warm` — Warm User

**Request**
```json
{
  "user_id": "AGKHLEW2SOWHNMFQIJGBECAF7INQ",
  "top_k": 10
}
```

**Response**
```json
{
  "query": "AGKHLEW2SOWHNMFQIJGBECAF7INQ",
  "model": "SASRec",
  "recommendations": [
    { "rank": 1, "parent_asin": "B07XYZ123", "title": "Neutrogena Hydro Boost..." },
    { "rank": 2, "parent_asin": "B08ABC456", "title": "CeraVe Moisturising Cream..." }
  ]
}
```

**What happens internally:** The user's full purchase history is fetched from the training dataset, converted to a padded token sequence of length 50, and fed through the SASRec transformer. The final hidden state is dot-producted against all item embeddings to produce a ranked score for every item in the catalog.

---

### Endpoint 2: `POST /recommend/cold` — Cold Start Item

**Request**
```json
{
  "parent_asin": "B09NEWITEM",
  "top_k": 5
}
```

**Response**
```json
{
  "query": "B09NEWITEM",
  "model": "ColdStartRetriever (Sentence Transformer + NearestNeighbors)",
  "recommendations": [
    { "rank": 1, "parent_asin": "B07OLD001", "title": "Similar Serum...", "score": 0.94 },
    { "rank": 2, "parent_asin": "B07OLD002", "title": "Another Similar Product...", "score": 0.91 }
  ]
}
```

**What happens internally:** The item's 384-dimensional text embedding is retrieved from the pre-built index. `scikit-learn` NearestNeighbors performs a cosine similarity search across all 112,590 item vectors and returns the closest matches.

---

### Endpoint 3: `GET /health`
```json
{ "status": "ok", "model": "sasrec-v1", "category": "All_Beauty" }
```

Used by Docker healthchecks and load balancers to verify the service is alive.

---

## Replication Guide

> Replicate this entire project from scratch by following these steps in order.

### Prerequisites
- Python 3.9+
- Git
- (Optional) Docker Desktop

### Step 1: Clone & Install
```bash
git clone <your-repo-url>
cd Recommendation_systems

# Install all pinned dependencies
pip install -r requirements.txt

# Install the project as an editable package (required for src.* imports)
pip install -e .
```

### Step 2: Download the Data
```bash
python src/data/download_data.py
# Downloads → data/raw/reviews_All_Beauty.parquet
#              data/raw/meta_All_Beauty.parquet
```

### Step 3: Run EDA (Optional but recommended)
```bash
jupyter notebook notebooks/01-eda-all-beauty.ipynb
```

### Step 4: Create Processed Datasets
```bash
python src/data/make_dataset.py
# Outputs → data/processed/train.parquet
#            data/processed/val.parquet
#            data/processed/test.parquet
```

### Step 5: Generate Text Embeddings
```bash
python src/features/build_text_features.py
# Outputs → data/processed/text_embeddings.parquet
# Note: Takes ~15–30 minutes on CPU for 112k items
```

### Step 6: Train the SASRec Model
```bash
python src/models/train.py
# Outputs → models/sasrec_weights.pth
# Takes ~2 minutes per epoch on CPU (20 epochs)
```

### Step 7: Evaluate
```bash
python src/models/evaluate.py
# Expected: HitRate@10 ≈ 14.63%, NDCG@10 ≈ 0.0704
```

### Step 8: Run the API
```bash
uvicorn src.api.main:app --reload --port 8000
# Open http://localhost:8000/docs
```

---

## Future Work

| Improvement | Expected Impact |
|-------------|----------------|
| Train on a larger category (e.g. Electronics) | Richer sequences → significantly higher HitRate |
| Add CLIP image embeddings to Cold Start | Better cold-start for visually distinctive items |
| Increase `hidden_units` to 128+ | More model capacity for complex patterns |
| Train for 50–100 epochs | Loss convergence → higher ranking quality |
| Implement A/B testing framework | Online measurement of CTR and real-world lift |
| Add user-level personalization to Cold Start | Hybrid scoring (content + collaborative) |
| Automated weekly retraining via GitHub Actions | Production-grade continuous training |

---

## References

- [SASRec: Self-Attentive Sequential Recommendation (Wang-Cheng Kang, Julian McAuley, 2018)](https://arxiv.org/abs/1808.09781)
- [Amazon Reviews 2023 Dataset (Hou et al., 2024)](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- [Sentence Transformers: Sentence-BERT (Reimers & Gurevych, 2019)](https://arxiv.org/abs/1908.10084)
- [CLIP: Learning Transferable Visual Models (Radford et al., 2021)](https://arxiv.org/abs/2103.00020)
