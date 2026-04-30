# Step 3: Exploratory Data Analysis (EDA)

**Project:** Amazon Hybrid Recommendation System  
**Category:** All_Beauty  
**Status:** ✅ Completed

---

## 1. Goal Description

The objective of Step 3 was to rigorously understand the characteristics, patterns, and potential flaws in the `All_Beauty` dataset. Before building any Recommendation System models (Content-Based or Sequential), it is critical to understand the distribution of the data to inform our preprocessing and feature engineering strategies.

## 2. Actions Taken & Findings

### Action 1: Programmatic EDA Setup
- **What we did:** We created helper visualization functions in `src/visualization/visualize.py` and generated an automated Jupyter Notebook (`notebooks/01-eda-all-beauty.ipynb`). We also ran a summary script (`src/data/eda_summary.py`) to extract core statistics directly from the raw Parquet files.
- **Why we did it:** To establish a reproducible, automated baseline for data inspection rather than manually guessing the dataset's structure. This aligns with MLOps best practices for data validation.

### Action 2: Review Interaction Analysis (User Activity)
- **What we did:** We calculated the total number of unique users, unique items, and the average number of reviews per user. 
- **Result:**
    - **Total Reviews:** 701,528
    - **Unique Users:** 631,986
    - **Average reviews per user:** 1.11
    - **Users with >= 5 reviews:** 1,620
- **Why it's important:** These metrics reveal **extreme data sparsity**. The vast majority of users only bought a single item. 
    - **Impact on Modeling:** Sequential models like SASRec cannot learn from users who only have 1 purchase (there is no sequence to predict). Therefore, in Step 4, we must apply a **5-core filter** (keeping only the 1,620 users with >= 5 interactions) to train the sequential ranker. 
    - **Impact on Business Goal:** The millions of items bought by 1-time users perfectly represent the **"Cold Start" problem**. We will use this sparse data to evaluate how well our Content-Based model can recommend items without relying on deep user histories.

### Action 3: Metadata Completeness Analysis (Item Features)
- **What we did:** We checked the 112,590 items in the metadata for missing values across all columns to evaluate our content-based modeling potential.
- **Result:**
    - **Total Items:** 112,590
    - **Missing values in `title`, `description`, `images`:** 0
    - **Missing values in `store`:** 11,331
    - **Missing values in `subtitle`, `author`, `bought_together`:** 112,590 (100% missing)
- **Why it's important:** The success of our Cold Start strategy relies entirely on being able to understand an item based purely on its text and images. 
    - **Impact on Modeling:** Finding out that `title`, `description`, and `images` are **100% complete** is an incredible result. It means we can immediately proceed to generate high-quality dense vector embeddings using **Sentence Transformers** and **CLIP** in Step 4 without having to design complex imputation pipelines for missing core text. We can safely drop the empty `subtitle` and `author` columns.

---

## 3. Conclusion & Next Steps

The EDA successfully validated our hypothesis: we have highly sparse user-interactions but incredibly rich and complete item metadata. 

**Proceed to Step 4 (Data Preprocessing):**
1. Filter the interaction data to create a dense 5-core dataset for the Sequential Model.
2. Generate textual (and potentially visual) embeddings for all 112,590 items using the complete metadata for the Cold Start Content Model.
