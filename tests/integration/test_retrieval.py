import pandas as pd
import numpy as np
import os
import pytest
from src.models.retrieval import ColdStartRetriever

def test_cold_start_retriever_logic(synthetic_text_embeddings, synthetic_meta):
    """Test that the retriever can find similar items from synthetic embeddings."""
    # Save synthetic data to disk for the retriever to load
    emb_path = "tests/integration/test_embeddings.parquet"
    meta_path = "tests/integration/test_meta.parquet"
    os.makedirs("tests/integration", exist_ok=True)
    
    synthetic_text_embeddings.to_parquet(emb_path)
    synthetic_meta.to_parquet(meta_path)
    
    try:
        retriever = ColdStartRetriever(emb_path, meta_path)
        
        sample_asin = synthetic_text_embeddings['parent_asin'].iloc[0]
        recs = retriever.find_similar_items(sample_asin, k=3)
        
        assert len(recs) == 3
        assert 'parent_asin' in recs.columns
        assert 'similarity_score' in recs.columns
        assert recs['parent_asin'].iloc[0] != sample_asin # Should not include itself in top results (find_similar_items slices [1:])
        
    finally:
        if os.path.exists(emb_path): os.remove(emb_path)
        if os.path.exists(meta_path): os.remove(meta_path)
