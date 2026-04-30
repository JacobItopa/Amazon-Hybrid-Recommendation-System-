import pandas as pd
import numpy as np
import os
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def create_text_features(meta_path, output_dir, model_name='all-MiniLM-L6-v2', batch_size=256):
    print(f"Loading metadata from {meta_path}...")
    meta = pd.read_parquet(meta_path)
    
    # We only need the items, so let's keep parent_asin, title, and description
    # Drop duplicates just in case there are any
    meta = meta.drop_duplicates(subset=['parent_asin'])
    
    print(f"Total unique items: {len(meta)}")
    
    print("Preparing text content...")
    # Handle potentially missing or non-string values
    titles = meta['title'].fillna('').astype(str)
    
    # Descriptions might be arrays of strings or single strings, let's normalize
    def clean_desc(desc):
        if desc is None:
            return ""
        if isinstance(desc, list) or isinstance(desc, np.ndarray):
            return " ".join([str(d) for d in desc])
        return str(desc)
        
    descriptions = meta['description'].apply(clean_desc)
    
    # Concatenate title and description
    texts = (titles + ". " + descriptions).tolist()
    item_ids = meta['parent_asin'].tolist()
    
    print(f"Loading Sentence Transformer model: {model_name}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = SentenceTransformer(model_name, device=device)
    
    print("Generating embeddings...")
    # Encode in batches to avoid OOM errors
    embeddings = model.encode(
        texts, 
        batch_size=batch_size, 
        show_progress_bar=True,
        convert_to_numpy=True
    )
    
    print("Saving text embeddings to parquet...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a DataFrame with the item_id and the embeddings as a list/array
    output_df = pd.DataFrame({
        'parent_asin': item_ids,
        'text_embedding': list(embeddings)
    })
    
    output_path = os.path.join(output_dir, 'text_embeddings.parquet')
    output_df.to_parquet(output_path, index=False)
    print(f"Successfully saved {len(output_df)} embeddings to {output_path}")

if __name__ == "__main__":
    RAW_META_PATH = os.path.abspath('data/raw/meta_All_Beauty.parquet')
    PROCESSED_DIR = os.path.abspath('data/processed')
    
    create_text_features(RAW_META_PATH, PROCESSED_DIR)
