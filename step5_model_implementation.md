# Step 5: Model Implementation

**Project:** Amazon Hybrid Recommendation System  
**Category:** All_Beauty  
**Status:** ✅ Architecture Complete

---

## 1. Goal Description

The objective of Step 5 was to architect the core Machine Learning models that power our Hybrid Recommendation System. We needed to translate our mathematical concepts into production-ready PyTorch and Scikit-Learn code.

## 2. Actions Taken

### Action 1: Sequential Data Loading (PyTorch)
- **Script:** `src/data/dataset.py`
- **What we did:** We created the `SASRecDataset` class. This PyTorch `Dataset` takes a user's purchase history and applies:
    - **Padding/Truncation:** Ensures all sequences are exactly length 50.
    - **Dynamic Negative Sampling:** For every item a user bought, it randomly samples an item they *didn't* buy. This is required to compute Binary Cross Entropy loss (teaching the model to rank real purchases higher than random items).

### Action 2: The SASRec Architecture
- **Script:** `src/models/sasrec.py`
- **What we did:** We implemented the **Self-Attentive Sequential Recommendation (SASRec)** model from scratch.
    - It uses an `nn.Embedding` layer to learn item representations.
    - It uses Positional Embeddings to understand the *order* of purchases.
    - It passes the sequence through Multi-Head Attention blocks with causal masking (so the model can't look into the future).
- **Result:** A highly optimized transformer model tailored for recommendation ranking.

### Action 3: The Training Loop
- **Script:** `src/models/train.py`
- **What we did:** We wrote the execution script that ties the Dataset and Model together. It initializes the `Adam` optimizer, runs the training loop over multiple epochs, and computes the loss. It saves the final trained weights to `models/sasrec_weights.pth`.

### Action 4: Content-Based Retrieval (Cold Start)
- **Script:** `src/models/retrieval.py`
- **What we did:** To solve the Cold Start problem, we implemented the `ColdStartRetriever` class. 
    - It loads the dense text embeddings generated in Step 4.
    - It fits a `NearestNeighbors` algorithm using Cosine Similarity.
    - **Result:** When given an item ID, it instantly retrieves the top 5 most semantically similar items based on their text descriptions.

---

## 3. Next Steps

With the architecture fully built, the final step in an offline project is **Step 6: Evaluation & Testing**. 

In Step 6, we will:
1. Run the training script to actually train SASRec.
2. Evaluate its performance on the Test Set using standard ranking metrics: **NDCG@10** and **HitRate@10**.
3. Create a final Jupyter Notebook to showcase the Hybrid System working end-to-end.
