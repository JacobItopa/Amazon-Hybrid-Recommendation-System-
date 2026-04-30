import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Resolve cross-src imports regardless of working directory
_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
_ROOT_DIR  = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))  # project root
sys.path.insert(0, _THIS_DIR)                                 # src/models
sys.path.insert(0, os.path.join(_THIS_DIR, '..', 'data'))    # src/data

from dataset import SASRecDataset, build_mappings
from sasrec import SASRec
from tqdm import tqdm

def train():
    # Parameters
    MAX_LEN = 50
    BATCH_SIZE = 128
    HIDDEN_UNITS = 50
    NUM_BLOCKS = 2
    NUM_HEADS = 1
    DROPOUT_RATE = 0.2
    LR = 0.0005
    NUM_EPOCHS = 20
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Paths — anchored to project root so they work from any working directory
    PROCESSED_DIR = os.path.join(_ROOT_DIR, 'data', 'processed')
    TRAIN_PATH = os.path.join(PROCESSED_DIR, 'train.parquet')
    VAL_PATH   = os.path.join(PROCESSED_DIR, 'val.parquet')
    TEST_PATH  = os.path.join(PROCESSED_DIR, 'test.parquet')
    
    print("Building index mappings...")
    user2idx, item2idx = build_mappings(TRAIN_PATH, VAL_PATH, TEST_PATH)
    num_users = len(user2idx)
    num_items = len(item2idx)
    print(f"Total Users: {num_users}, Total Items: {num_items}")
    
    print("Loading dataset...")
    train_dataset = SASRecDataset(TRAIN_PATH, item2idx, user2idx, maxlen=MAX_LEN, is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print("Initializing model...")
    model = SASRec(
        num_items=num_items,
        maxlen=MAX_LEN,
        hidden_units=HIDDEN_UNITS,
        num_blocks=NUM_BLOCKS,
        num_heads=NUM_HEADS,
        dropout_rate=DROPOUT_RATE
    ).to(device)
    
    # Standard BCE loss for SASRec positive vs negative pairs
    bce_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    os.makedirs(os.path.join(_ROOT_DIR, 'models'), exist_ok=True)
    
    # Training Loop
    model.train()
    for epoch in range(1, NUM_EPOCHS + 1):
        total_loss = 0.0
        
        # We use tqdm to show a progress bar for the batches
        batch_iterator = tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}")
        
        for batch in batch_iterator:
            inputs = batch['inputs'].to(device)
            pos_targets = batch['pos_targets'].to(device)
            neg_targets = batch['neg_targets'].to(device)
            
            optimizer.zero_grad()
            
            # Get logits
            pos_logits, neg_logits = model.predict(inputs, pos_targets, neg_targets)
            
            # Compute loss only on non-padded elements (where pos_targets != 0)
            valid_mask = (pos_targets != 0)
            
            pos_labels = torch.ones_like(pos_logits)
            neg_labels = torch.zeros_like(neg_logits)
            
            loss_pos = bce_criterion(pos_logits[valid_mask], pos_labels[valid_mask])
            loss_neg = bce_criterion(neg_logits[valid_mask], neg_labels[valid_mask])
            
            loss = loss_pos + loss_neg
            
            loss.backward()
            # Clip gradients to prevent exploding values → NaN
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            total_loss += loss.item()
            batch_iterator.set_postfix({'Loss': f"{loss.item():.4f}"})
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch} Completed. Average Loss: {avg_loss:.4f}")
        
    weights_path = os.path.join(_ROOT_DIR, 'models', 'sasrec_weights.pth')
    torch.save(model.state_dict(), weights_path)
    print(f"Model saved to {weights_path}")

if __name__ == "__main__":
    train()
