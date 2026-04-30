import os
from datasets import load_dataset
import pandas as pd

def main():
    # Define directories
    raw_dir = os.path.join("data", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    print("Loading All_Beauty reviews from Hugging Face datasets...")
    # Using trust_remote_code=True as required by the dataset authors
    # This might take a while depending on internet speed
    reviews = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023", 
        "raw_review_All_Beauty", 
        trust_remote_code=True,
        split="full"
    )
    
    print("Saving reviews to parquet...")
    reviews_path = os.path.join(raw_dir, "reviews_All_Beauty.parquet")
    reviews.to_parquet(reviews_path)
    print(f"Saved to {reviews_path}")
    
    print("\nLoading All_Beauty metadata from Hugging Face datasets...")
    meta = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023", 
        "raw_meta_All_Beauty", 
        trust_remote_code=True,
        split="full"
    )
    
    print("Saving metadata to parquet...")
    meta_path = os.path.join(raw_dir, "meta_All_Beauty.parquet")
    meta.to_parquet(meta_path)
    print(f"Saved to {meta_path}")
    
    print("\nDownload and conversion completed successfully!")

if __name__ == "__main__":
    main()
