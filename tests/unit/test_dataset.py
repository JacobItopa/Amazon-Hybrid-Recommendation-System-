import os
import pandas as pd
import pytest
from src.data.dataset import SASRecDataset

def test_dataset_length(synthetic_reviews, mappings):
    """Test that the dataset returns one item per user."""
    _, item2idx = mappings
    user2idx = {u: i for i, u in enumerate(synthetic_reviews['user_id'].unique())}
    
    # We need to save the synthetic reviews to a temporary parquet file because SASRecDataset reads from disk
    tmp_path = "tests/unit/tmp_train.parquet"
    os.makedirs("tests/unit", exist_ok=True)
    synthetic_reviews.to_parquet(tmp_path)
    
    try:
        dataset = SASRecDataset(tmp_path, item2idx, user2idx, maxlen=50)
        assert len(dataset) == len(user2idx)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def test_dataset_item_format(synthetic_reviews, mappings):
    """Test the structure of a single dataset item."""
    _, item2idx = mappings
    user2idx = {u: i for i, u in enumerate(synthetic_reviews['user_id'].unique())}
    
    tmp_path = "tests/unit/tmp_train_2.parquet"
    synthetic_reviews.to_parquet(tmp_path)
    
    try:
        dataset = SASRecDataset(tmp_path, item2idx, user2idx, maxlen=50)
        item = dataset[0]
        
        assert "inputs" in item
        assert "pos_targets" in item
        assert "neg_targets" in item
        
        assert item["inputs"].shape == (50,)
        assert item["pos_targets"].shape == (50,)
        assert item["neg_targets"].shape == (50,)
        
        # Inputs and pos_targets should be shifted by 1
        # (ignoring padding)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
