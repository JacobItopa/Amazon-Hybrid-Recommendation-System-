# Step 1: Problem Definition & Scoping

**Project:** Amazon Hybrid Recommendation System  
**Date:** 2026-04-29  
**Status:** ✅ Approved & Finalised

---

## 1. Business Objective

**Stakeholder:** Amazon (Platform / Seller Growth Team)  
**End User:** Amazon shoppers browsing for products.

### Core Problem Statement
> *"When a seller lists a brand new product with zero reviews, how do we surface it to the right buyers so it can gain traction?"*

New product listings suffer from the **Cold Start Problem** — collaborative filtering methods (which rely on user interaction history) cannot recommend an item that has never been purchased or rated. The system must be able to evaluate a product purely from its **content** (title, description, category, images) and connect it to users who have demonstrated affinity for similar content.

### Why This Matters (Business Impact)
- A seller's first sale is the hardest. Without early traction, new listings are buried by the ranking algorithm, creating a feedback loop that entrenches popular items.
- Solving cold start directly increases **seller retention**, **catalog diversity**, and **long-term platform revenue**.
- For buyers, it enables **discovery** — surfacing niche or new products they would never find through search alone.

---

## 2. Success Metrics

### Primary Offline Metrics (Ranking Quality)
These metrics evaluate how good the model's ranked list of recommendations is, without needing a live A/B test.

| Metric | Definition | Why It Matters |
|---|---|---|
| **NDCG@K** | Normalised Discounted Cumulative Gain at K | Rewards placing the correct item higher in the ranked list. Getting the right item at position #1 scores higher than at position #8. |
| **Recall@K** (Hit Rate@K) | Proportion of test cases where the held-out item appears in the top-K predictions | Directly measures: "Did the system find the right item within K guesses?" |

> **K = 10** will be the primary evaluation threshold, consistent with the literature on sequential recommendation (e.g., BERT4Rec, SASRec papers).

### Secondary Offline Metrics (Beyond Accuracy)
These ensure the system is not just "accurate" but also genuinely useful.

| Metric | Definition | Why It Matters |
|---|---|---|
| **Catalog Coverage** | % of unique items recommended across all users | Prevents the model from recommending only the top 100 popular items to everyone. |
| **Novelty** | Average popularity rank of recommended items (lower pop = more novel) | Measures ability to surface niche/new products — directly tied to the cold-start business goal. |
| **Intra-List Diversity** | Average pairwise distance between items in a single recommendation list | Ensures the user gets a varied set of recommendations, not 10 near-identical products. |

### Real-World Proxy (Production)
In a live system, these offline metrics proxy the real business KPIs:
- NDCG@K → **Click-Through Rate (CTR)**
- Recall@K → **Conversion Rate**
- Novelty / Coverage → **New Seller First-Sale Rate**

---

## 3. ML Task Framing

### Decision: Why Ranking over Rating Prediction
Predicting a star rating (e.g., "this user will give this item 4.2 stars") is outdated. The modern and more business-relevant framing is **ranking**: given a user's context, produce an ordered list of the most relevant next items.

### Chosen Architecture: Two-Stage Hybrid Pipeline

This project will build a **hybrid system** that combines two complementary models into a single pipeline. This resolves the fundamental tension between the cold-start problem and sequential personalisation.

```
User Query / Context
        │
        ▼
┌───────────────────────────────────┐
│  STAGE 1: RETRIEVAL (Cold Start)  │
│  Content-Based Filtering          │
│  - Item text embeddings           │
│    (Sentence Transformers)        │
│  - Item image embeddings (CLIP)   │
│  Output: Top-N candidate items    │
│          (e.g., N = 100)          │
└──────────────┬────────────────────┘
               │
               ▼
┌───────────────────────────────────┐
│  STAGE 2: RANKING (Personalise)   │
│  Sequential Next-Item Prediction  │
│  - Model: SASRec (Self-Attention) │
│  - Input: User's last 5 purchases │
│  - Re-ranks the N candidates      │
│  Output: Final Top-K list (K=10)  │
└───────────────────────────────────┘
```

#### Stage 1 — Content-Based Retrieval (Solves Cold Start)
- **Task:** Embed all items into a shared vector space using their content (text + image). At query time, find the nearest-neighbour items to what the user has been looking at.
- **Models:** 
  - Text: `sentence-transformers` (e.g., `all-MiniLM-L6-v2`) on title + description.
  - Image: OpenAI `CLIP` on product images.
- **Why it solves cold start:** A brand-new item with zero reviews still has a title, description, category, and image. It can immediately be placed in the embedding space and retrieved.
- **Output:** A shortlist of ~100 candidate items per user query.

#### Stage 2 — Sequential Ranking (Personalisation)
- **Task:** Given the candidate shortlist and the user's purchase history sequence, re-rank items by predicted next-purchase probability.
- **Model:** **SASRec** (Self-Attentive Sequential Recommendation) — chosen over BERT4Rec for:
  - Faster training (unidirectional attention, causal masking)
  - Equally strong benchmark performance
  - More practical for a portfolio project
- **Input:** A user's ordered sequence of last 5 purchased item IDs.
- **Output:** A final ranked list of Top-K=10 items.

---

## 4. Feasibility Assessment

### Data ✅
**Dataset: Amazon Reviews 2023**  
*(Source: https://amazon-reviews-2023.github.io/)*

| Requirement | Available? | Detail |
|---|---|---|
| Timestamps for sequential modelling | ✅ | `timestamp` field on every review/purchase |
| Item metadata for cold-start | ✅ | `title`, `description`, `features`, `category` fields |
| Product images for CLIP embeddings | ✅ | `images` field with URLs in metadata |
| Scale for deep learning | ✅ | Millions of reviews across 30+ categories |

> **Decision:** We will proceed with the **`All_Beauty`** category. It contains ~701,000 reviews and ~112,000 items, which guarantees the total dataset size remains well under 1 GB (and downloads quickly). It still possesses the rich metadata and image data required to tackle the cold-start objective.

### Compute ✅
| Component | Requirement | Resource |
|---|---|---|
| EDA & Preprocessing | CPU | Local machine |
| Sentence Transformer embeddings | CPU/GPU | Local machine (GPU preferred) |
| CLIP image embeddings | GPU | Local machine / Google Colab |
| SASRec training | GPU | Local machine / Google Colab |
| API serving | CPU | Google Cloud Run (Free Tier) |

### Team & Time ✅
- Solo project, structured to be completed in iterative steps.
- Each step produces a standalone artefact (notebook, script, model file) making the work resumable at any stage.

---

## 5. What This Project Will Demonstrate

By completing this project, the following production-grade skills will be evidenced:

1. **MLOps Pipeline Design** — A two-stage, composable retrieval + ranking system.
2. **Multimodal ML** — Combining text (Sentence Transformers) and image (CLIP) embeddings.
3. **Deep Learning for RecSys** — Implementing and training SASRec from first principles or a clean library.
4. **Offline Evaluation Rigor** — Proper train/val/test splitting by time, computing NDCG@K and Recall@K.
5. **Production Deployment** — FastAPI wrapper, Docker container, deployed to Google Cloud Run.
6. **MLOps Monitoring** — Data drift detection on incoming item features for the cold-start pipeline.

---

*Next Step → Step 2: Data Collection & Integration*  
*Decision required: Confirm product category (Electronics recommended).*
