import pandas as pd
import numpy as np
import os
import torch
import requests
from io import BytesIO
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

def fetch_image(url, timeout=5):
    """Fetches an image from a URL and returns a PIL Image."""
    if not url:
        return None
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content)).convert("RGB")
        return img
    except Exception:
        return None

def extract_image_url(image_list):
    """Extracts the best available image URL from the metadata images list."""
    if not image_list or len(image_list) == 0:
        return None
    
    first_img = image_list[0]
    if isinstance(first_img, dict):
        # Prefer hi_res, then large, then thumb
        for key in ['hi_res', 'large', 'thumb']:
            if first_img.get(key):
                return first_img[key]
    return None

def create_image_features(meta_path, output_dir, model_name='openai/clip-vit-base-patch32', batch_size=64, max_workers=10):
    print(f"Loading metadata from {meta_path}...")
    meta = pd.read_parquet(meta_path)
    meta = meta.drop_duplicates(subset=['parent_asin'])
    
    print("Extracting image URLs...")
    meta['image_url'] = meta['images'].apply(extract_image_url)
    
    # Filter items that actually have URLs
    valid_meta = meta.dropna(subset=['image_url']).copy()
    print(f"Items with valid image URLs: {len(valid_meta)} / {len(meta)}")
    
    item_ids = valid_meta['parent_asin'].tolist()
    urls = valid_meta['image_url'].tolist()
    
    print(f"Loading CLIP model: {model_name}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    
    embeddings_list = []
    processed_ids = []
    
    print(f"Fetching images and generating embeddings in batches of {batch_size}...")
    
    # Process in batches
    for i in tqdm(range(0, len(urls), batch_size)):
        batch_urls = urls[i:i+batch_size]
        batch_ids = item_ids[i:i+batch_size]
        
        # Fetch images concurrently
        images = []
        valid_batch_ids = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_id = {executor.submit(fetch_image, url): item_id for url, item_id in zip(batch_urls, batch_ids)}
            for future in as_completed(future_to_id):
                item_id = future_to_id[future]
                img = future.result()
                if img is not None:
                    images.append(img)
                    valid_batch_ids.append(item_id)
        
        if not images:
            continue
            
        # Encode images
        try:
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                image_features = model.get_image_features(**inputs)
                # Normalize features
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            
            embeddings_list.extend(image_features.cpu().numpy())
            processed_ids.extend(valid_batch_ids)
            
        except Exception as e:
            print(f"Error encoding batch: {e}")
            continue
            
    print("Saving image embeddings to parquet...")
    os.makedirs(output_dir, exist_ok=True)
    
    output_df = pd.DataFrame({
        'parent_asin': processed_ids,
        'image_embedding': list(embeddings_list)
    })
    
    output_path = os.path.join(output_dir, 'image_embeddings.parquet')
    output_df.to_parquet(output_path, index=False)
    print(f"Successfully saved {len(output_df)} image embeddings to {output_path}")

if __name__ == "__main__":
    RAW_META_PATH = os.path.abspath('data/raw/meta_All_Beauty.parquet')
    PROCESSED_DIR = os.path.abspath('data/processed')
    
    # Using 32 max workers to speed up I/O bound image fetching
    create_image_features(RAW_META_PATH, PROCESSED_DIR, max_workers=32)
