import pandas as pd
import os

def create_sequential_dataset(reviews_path, output_dir, core_filter=5):
    """
    Filters users based on interaction count and splits the sequences 
    into Train/Validation/Test using Leave-One-Out strategy.
    """
    print(f"Loading raw reviews from {reviews_path}...")
    df = pd.read_parquet(reviews_path)
    
    print(f"Initial interactions: {len(df)}")
    print(f"Initial unique users: {df['user_id'].nunique()}")
    
    # 1. Apply K-core filter
    user_counts = df['user_id'].value_counts()
    valid_users = user_counts[user_counts >= core_filter].index
    
    df_filtered = df[df['user_id'].isin(valid_users)].copy()
    
    print(f"\nAfter {core_filter}-core filter:")
    print(f"Remaining interactions: {len(df_filtered)}")
    print(f"Remaining unique users: {df_filtered['user_id'].nunique()}")
    
    # 2. Sort by user and timestamp
    df_filtered = df_filtered.sort_values(by=['user_id', 'timestamp'])
    
    # 3. Create sequences and Leave-One-Out split
    # For each user:
    # Test = Last item
    # Val = Second to last item
    # Train = All preceding items
    
    print("\nSplitting into Train/Val/Test (Leave-One-Out)...")
    
    # Add a sequence number for each user's interactions (starting from the back)
    df_filtered['rank_latest'] = df_filtered.groupby('user_id')['timestamp'].rank(method='first', ascending=False)
    
    # Test set: Rank 1 (The very last interaction)
    test_df = df_filtered[df_filtered['rank_latest'] == 1].drop(columns=['rank_latest'])
    
    # Validation set: Rank 2 (The second to last interaction)
    val_df = df_filtered[df_filtered['rank_latest'] == 2].drop(columns=['rank_latest'])
    
    # Train set: Rank 3 and greater (All previous interactions)
    train_df = df_filtered[df_filtered['rank_latest'] >= 3].drop(columns=['rank_latest'])
    
    print(f"Train interactions: {len(train_df)}")
    print(f"Validation interactions: {len(val_df)}")
    print(f"Test interactions: {len(test_df)}")
    
    # Save to processed directory
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, 'train.parquet')
    val_path = os.path.join(output_dir, 'val.parquet')
    test_path = os.path.join(output_dir, 'test.parquet')
    
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)
    
    print(f"\nSaved processed datasets to {output_dir}")

if __name__ == "__main__":
    RAW_REVIEWS_PATH = os.path.abspath('data/raw/reviews_All_Beauty.parquet')
    PROCESSED_DIR = os.path.abspath('data/processed')
    
    create_sequential_dataset(RAW_REVIEWS_PATH, PROCESSED_DIR, core_filter=5)
