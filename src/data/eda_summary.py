import pandas as pd
import os

def run_eda_summary():
    RAW_DIR = os.path.abspath('data/raw')
    REVIEWS_PATH = os.path.join(RAW_DIR, 'reviews_All_Beauty.parquet')
    META_PATH = os.path.join(RAW_DIR, 'meta_All_Beauty.parquet')
    
    print("Loading Data...")
    reviews = pd.read_parquet(REVIEWS_PATH)
    meta = pd.read_parquet(META_PATH)
    
    print("\n--- REVIEWS SUMMARY ---")
    print(f"Total reviews: {len(reviews)}")
    user_counts = reviews['user_id'].value_counts()
    print(f"Unique Users: {len(user_counts)}")
    print(f"Avg reviews per user: {user_counts.mean():.2f}")
    print(f"Users with >= 5 reviews: {len(user_counts[user_counts >= 5])}")
    
    item_counts = reviews['parent_asin'].value_counts()
    print(f"Unique Items: {len(item_counts)}")
    print(f"Avg reviews per item: {item_counts.mean():.2f}")
    
    print("\n--- METADATA SUMMARY ---")
    print(f"Total Meta items: {len(meta)}")
    missing = meta.isnull().sum()
    print("Missing Values:")
    print(missing[missing > 0])
    
if __name__ == "__main__":
    run_eda_summary()
