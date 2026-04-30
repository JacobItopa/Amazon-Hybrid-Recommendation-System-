"""
Shared pytest fixtures available to all tests.
All fixtures create fully in-memory, synthetic data so no
actual data files or model weights are required.
"""
import os
import pandas as pd
import numpy as np
import torch
import pytest

# ── Synthetic data constants ──────────────────────────────────────────────────
NUM_USERS = 10
NUM_ITEMS = 50
SEQ_LEN   = 8   # interactions per user
MAXLEN    = 50
HIDDEN    = 16
EMB_DIM   = 8   # small embedding for fast tests


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def synthetic_reviews():
    """DataFrame mimicking the filtered train/val/test parquet format."""
    rng = np.random.default_rng(42)
    rows = []
    for uid in range(1, NUM_USERS + 1):
        items = rng.choice(NUM_ITEMS, size=SEQ_LEN, replace=False)
        for rank, item in enumerate(items):
            rows.append({
                "user_id":     f"USER_{uid:03d}",
                "parent_asin": f"ITEM_{item:04d}",
                "timestamp":   1_000_000 + rank * 1000,
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def mappings(synthetic_reviews):
    """Consistent user2idx and item2idx (1-indexed; 0 = padding)."""
    users = synthetic_reviews["user_id"].unique()
    items = synthetic_reviews["parent_asin"].unique()
    user2idx = {u: i + 1 for i, u in enumerate(users)}
    item2idx = {a: i + 1 for i, a in enumerate(items)}
    return user2idx, item2idx


@pytest.fixture(scope="session")
def num_items(mappings):
    _, item2idx = mappings
    return len(item2idx)


@pytest.fixture(scope="session")
def sasrec_model(num_items):
    """A tiny untrained SASRec instance (no I/O needed)."""
    from src.models.sasrec import SASRec
    model = SASRec(
        num_items=num_items,
        maxlen=MAXLEN,
        hidden_units=HIDDEN,
        num_blocks=1,
        num_heads=1,
        dropout_rate=0.0,   # deterministic for tests
    )
    model.eval()
    return model


@pytest.fixture(scope="session")
def synthetic_text_embeddings():
    """
    DataFrame with columns ['parent_asin', 'text_embedding'] matching the
    output of build_text_features.py.
    """
    rng = np.random.default_rng(0)
    asins = [f"ITEM_{i:04d}" for i in range(NUM_ITEMS)]
    vecs  = rng.standard_normal((NUM_ITEMS, EMB_DIM)).astype(np.float32)
    # L2-normalise (as Sentence Transformers does)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return pd.DataFrame({"parent_asin": asins, "text_embedding": list(vecs)})


@pytest.fixture(scope="session")
def synthetic_meta():
    """Minimal metadata DataFrame."""
    asins = [f"ITEM_{i:04d}" for i in range(NUM_ITEMS)]
    return pd.DataFrame({
        "parent_asin":  asins,
        "title":        [f"Beauty Product {i}" for i in range(NUM_ITEMS)],
        "main_category": ["All_Beauty"] * NUM_ITEMS,
    })
