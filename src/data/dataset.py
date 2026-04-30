import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random

class SASRecDataset(Dataset):
    def __init__(self, data_path, item2idx, user2idx, maxlen=50, is_train=True):
        self.maxlen = maxlen
        self.is_train = is_train
        
        # Load the data
        df = pd.read_parquet(data_path)
        
        # Map IDs to indices (0 is reserved for padding)
        df['user_idx'] = df['user_id'].map(user2idx)
        df['item_idx'] = df['parent_asin'].map(item2idx)
        
        # Drop rows where item_idx is NaN (unseen items during mapping)
        df = df.dropna(subset=['item_idx', 'user_idx'])
        df['item_idx'] = df['item_idx'].astype(int)
        df['user_idx'] = df['user_idx'].astype(int)
        
        # Group by user to form sequences
        self.user_seqs = df.groupby('user_idx')['item_idx'].apply(list).to_dict()
        self.users = list(self.user_seqs.keys())
        self.num_items = len(item2idx)
        
    def __len__(self):
        return len(self.users)
        
    def __getitem__(self, index):
        user = self.users[index]
        seq = self.user_seqs[user]
        
        # We need seq to be [item_1, item_2, ..., item_n]
        # Input will be seq[:-1]
        # Target will be seq[1:]
        
        if len(seq) < 2:
            # Handle edge case where sequence is too short (shouldn't happen with 5-core)
            seq = [0, seq[0]] if len(seq) > 0 else [0, 0]
            
        inputs = seq[:-1]
        pos_targets = seq[1:]
        
        # Truncate to maxlen
        inputs = inputs[-self.maxlen:]
        pos_targets = pos_targets[-self.maxlen:]
        
        # Negative sampling
        neg_targets = []
        for _ in pos_targets:
            # Sample a random item not in the user's sequence
            neg_item = random.randint(1, self.num_items)
            while neg_item in seq:
                neg_item = random.randint(1, self.num_items)
            neg_targets.append(neg_item)
            
        # Pad sequences (0 is the padding token)
        pad_len = self.maxlen - len(inputs)
        
        inputs = [0] * pad_len + inputs
        pos_targets = [0] * pad_len + pos_targets
        neg_targets = [0] * pad_len + neg_targets
        
        return {
            'user': torch.tensor(user, dtype=torch.long),
            'inputs': torch.tensor(inputs, dtype=torch.long),
            'pos_targets': torch.tensor(pos_targets, dtype=torch.long),
            'neg_targets': torch.tensor(neg_targets, dtype=torch.long)
        }

def build_mappings(train_path, val_path, test_path):
    """Builds consistent user and item integer indices (1-indexed) across all splits."""
    df_train = pd.read_parquet(train_path)
    df_val = pd.read_parquet(val_path)
    df_test = pd.read_parquet(test_path)
    
    all_users = pd.concat([df_train['user_id'], df_val['user_id'], df_test['user_id']]).unique()
    all_items = pd.concat([df_train['parent_asin'], df_val['parent_asin'], df_test['parent_asin']]).unique()
    
    # 0 is reserved for padding!
    user2idx = {u: i+1 for i, u in enumerate(all_users)}
    item2idx = {item: i+1 for i, item in enumerate(all_items)}
    
    return user2idx, item2idx
