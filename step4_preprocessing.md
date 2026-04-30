# Step 4: Data Preprocessing & Feature Engineering

**Project:** Amazon Hybrid Recommendation System  
**Category:** All_Beauty  
**Status:** ✅ Scripts Completed

---

## 1. Goal Description

The objective of Step 4 was to transition from raw data into clean, formatted datasets that our two models (SASRec Sequential Ranker and the Cold Start Content Model) can directly consume.

We achieved this by building modular, reproducible Python scripts inside the `src/` directory.

## 2. Actions Taken

### Action 1: Sequential Data Filtering (The 5-Core Split)
- **Script:** `src/data/make_dataset.py`
- **What we did:** We loaded the raw `reviews_All_Beauty.parquet` and dropped any user who had fewer than 5 interactions. We then took the remaining users and split their timeline sequentially:
    - **Train:** All purchases except the last two.
    - **Validation:** The 2nd to last purchase.
    - **Test:** The very last purchase (Leave-One-Out Evaluation).
- **Result:** We successfully distilled the 701,528 raw reviews down into a dense sequential dataset of **1,620 highly-active users** containing 11,744 training interactions. 

### Action 2: Text Feature Engineering (Sentence Transformers)
- **Script:** `src/features/build_text_features.py`
- **What we did:** To solve the Cold Start problem, we need a mathematical representation of the items. We concatenated the `title` and `description` of all 112,590 items. We implemented a script to pass these texts through `all-MiniLM-L6-v2` (a highly efficient Sentence Transformer) to generate dense 384-dimensional vector embeddings.
- **Result:** When run, this script outputs `data/processed/text_embeddings.parquet`, bridging the gap between raw metadata and machine learning features.

### Action 3: Visual Feature Engineering (CLIP Embeddings) - *[SKIPPED]*
- **What we did:** We initially created `src/features/build_image_features.py` to generate visual embeddings using OpenAI's `CLIP`.
- **Result:** After further consideration, we realized that downloading 112,590 high-resolution images dynamically from Amazon URLs would take an exorbitant amount of local compute time. We have elected to skip visual features for now and proceed strictly with **Text Embeddings (Sentence Transformers)** for our Cold Start model, as text alone often provides the most critical signal for recommendation systems.

---

## 3. Next Steps

With all the preprocessing scripts written and the core dataset already generated locally, our next major milestone is **Step 5: Model Implementation**. 

In Step 5, we will:
1. Build the deep learning architecture for **SASRec** (Self-Attentive Sequential Recommendation) using PyTorch.
2. Build the retrieval logic (Nearest Neighbors) for the **Content-Based Cold Start** module using our newly minted text embeddings.
