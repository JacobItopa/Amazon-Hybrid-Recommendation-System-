import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data')))

from dataset import build_mappings
from sasrec import SASRec


# ── Ranking metrics ──────────────────────────────────────────────────────────

def ndcg_at_k(pred_rank: int, k: int = 10) -> float:
    """
    Returns NDCG@K for a single item ranked at `pred_rank`.
    pred_rank is 0-indexed (0 = the best rank).
    """
    if pred_rank < k:
        return 1.0 / np.log2(pred_rank + 2)   # +2 because log2(1) = 0
    return 0.0


def hit_at_k(pred_rank: int, k: int = 10) -> float:
    """Returns 1 if the item is within the top-k, else 0."""
    return 1.0 if pred_rank < k else 0.0


# ── Evaluation loop ──────────────────────────────────────────────────────────

def evaluate(model, test_df, train_df, item2idx, device, maxlen=50, num_neg=100, k=10):
    """
    Leave-One-Out evaluation with 100-negative sampling.

    For every user in test_df:
      1. Take the single test item (their last real purchase).
      2. Sample `num_neg` items they never interacted with.
      3. Rank all num_neg+1 items with the trained model.
      4. Record HitRate@K and NDCG@K.
    """
    model.eval()
    all_items = set(item2idx.values())

    # Pre-build a per-user set of interacted items for fast lookup
    user_history = (
        train_df.groupby('user_id')['parent_asin']
        .apply(lambda x: set(x.map(item2idx).dropna().astype(int)))
        .to_dict()
    )

    hits, ndcgs = [], []

    for _, row in test_df.iterrows():
        user_id = row['user_id']
        true_item_raw = row['parent_asin']

        if true_item_raw not in item2idx:
            continue
        true_item_idx = item2idx[true_item_raw]

        # Build user's training sequence
        seen = user_history.get(user_id, set())
        user_seq = list(seen)
        user_seq = user_seq[-maxlen:]

        # Pad
        pad_len = maxlen - len(user_seq)
        padded_seq = [0] * pad_len + user_seq

        # Sample negatives (items not in the user's history)
        neg_items = []
        candidates = list(all_items - seen - {true_item_idx})
        if len(candidates) < num_neg:
            continue
        neg_items = np.random.choice(candidates, size=num_neg, replace=False).tolist()

        # All candidate items: [true_item] + neg_items
        candidate_items = [true_item_idx] + neg_items

        # Tensors
        seq_tensor = torch.tensor([padded_seq], dtype=torch.long, device=device)  # (1, maxlen)
        cand_tensor = torch.tensor([candidate_items], dtype=torch.long, device=device)  # (1, num_neg+1)

        with torch.no_grad():
            # Get sequence embedding at final position
            seq_emb = model(seq_tensor)           # (1, maxlen, hidden)
            final_emb = seq_emb[:, -1, :]        # (1, hidden)

            # Score each candidate
            cand_emb = model.item_emb(cand_tensor)  # (1, num_neg+1, hidden)
            scores = (final_emb.unsqueeze(1) * cand_emb).sum(dim=-1).squeeze(0)  # (num_neg+1,)

        # Rank: higher score = better
        scores_np = scores.cpu().numpy()
        sorted_indices = np.argsort(-scores_np)   # descending
        rank = int(np.where(sorted_indices == 0)[0][0])   # rank of true item (idx 0 in candidate list)

        hits.append(hit_at_k(rank, k))
        ndcgs.append(ndcg_at_k(rank, k))

    hr = float(np.mean(hits)) if hits else 0.0
    ndcg = float(np.mean(ndcgs)) if ndcgs else 0.0
    return hr, ndcg


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/processed'))
    MODELS_DIR    = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../models'))

    TRAIN_PATH = os.path.join(PROCESSED_DIR, 'train.parquet')
    VAL_PATH   = os.path.join(PROCESSED_DIR, 'val.parquet')
    TEST_PATH  = os.path.join(PROCESSED_DIR, 'test.parquet')
    WEIGHTS    = os.path.join(MODELS_DIR,    'sasrec_weights.pth')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Building mappings…")
    user2idx, item2idx = build_mappings(TRAIN_PATH, VAL_PATH, TEST_PATH)
    num_items = len(item2idx)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df  = pd.read_parquet(TEST_PATH)

    print("Loading model…")
    model = SASRec(num_items=num_items).to(device)

    if not os.path.exists(WEIGHTS):
        print(f"\n⚠  No weights found at {WEIGHTS}.")
        print("   Please run  python src/models/train.py  first, then re-run this script.")
        sys.exit(1)

    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    print("Weights loaded successfully.")

    print("\nRunning evaluation (100-negative sampling, K=10)…")
    hr, ndcg = evaluate(model, test_df, train_df, item2idx, device, k=10)

    print("\n" + "=" * 40)
    print(f"  HitRate@10 : {hr:.4f}  ({hr*100:.2f}%)")
    print(f"  NDCG@10    : {ndcg:.4f}")
    print("=" * 40)
    print(f"\nRandom-chance baseline HitRate@10 = {10/101:.4f} ({10/101*100:.2f}%)")
