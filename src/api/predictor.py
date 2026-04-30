import os
import sys
import torch
import pandas as pd

_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
sys.path.insert(0, os.path.join(_ROOT_DIR, 'src', 'models'))
sys.path.insert(0, os.path.join(_ROOT_DIR, 'src', 'data'))

from dataset import build_mappings
from sasrec import SASRec
from retrieval import ColdStartRetriever

class RecommendationEngine:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Paths
        self.processed_dir = os.path.join(_ROOT_DIR, 'data', 'processed')
        self.models_dir = os.path.join(_ROOT_DIR, 'models')
        self.raw_dir = os.path.join(_ROOT_DIR, 'data', 'raw')
        
        self._load_mappings()
        self._load_sasrec()
        self._load_retriever()
        
    def _load_mappings(self):
        print("Loading mappings...")
        self.user2idx, self.item2idx = build_mappings(
            os.path.join(self.processed_dir, 'train.parquet'),
            os.path.join(self.processed_dir, 'val.parquet'),
            os.path.join(self.processed_dir, 'test.parquet')
        )
        self.idx2item = {v: k for k, v in self.item2idx.items()}
        
        # Load user histories for SASRec
        train_df = pd.read_parquet(os.path.join(self.processed_dir, 'train.parquet'))
        self.user_histories = train_df.groupby('user_id')['parent_asin'].apply(list).to_dict()
        
        # Load metadata for titles
        self.meta_df = pd.read_parquet(os.path.join(self.raw_dir, 'meta_All_Beauty.parquet')).drop_duplicates('parent_asin')
        
    def _load_sasrec(self):
        print("Loading SASRec...")
        self.sasrec = SASRec(num_items=len(self.item2idx)).to(self.device)
        weights_path = os.path.join(self.models_dir, 'sasrec_weights.pth')
        if os.path.exists(weights_path):
            self.sasrec.load_state_dict(torch.load(weights_path, map_location=self.device))
            self.sasrec.eval()
        else:
            print(f"WARNING: SASRec weights not found at {weights_path}")
            
    def _load_retriever(self):
        print("Loading Cold Start Retriever...")
        embeddings_path = os.path.join(self.processed_dir, 'text_embeddings.parquet')
        meta_path = os.path.join(self.raw_dir, 'meta_All_Beauty.parquet')
        if os.path.exists(embeddings_path):
            self.retriever = ColdStartRetriever(embeddings_path, meta_path)
        else:
            self.retriever = None
            print(f"WARNING: Embeddings not found at {embeddings_path}")
            
    def get_title(self, asin):
        matches = self.meta_df[self.meta_df['parent_asin'] == asin]['title'].values
        return matches[0] if len(matches) > 0 else "Unknown Item"

    def predict_warm(self, user_id, top_k=10, maxlen=50):
        if user_id not in self.user_histories:
            raise ValueError(f"User {user_id} not found in training history.")
            
        history = self.user_histories[user_id]
        seq_indices = [self.item2idx[a] for a in history if a in self.item2idx]
        seq_indices = seq_indices[-maxlen:]
        padded = [0] * (maxlen - len(seq_indices)) + seq_indices
        
        seq_tensor = torch.tensor([padded], dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            seq_emb = self.sasrec(seq_tensor)
            final = seq_emb[:, -1, :]
            all_embs = self.sasrec.item_emb.weight
            scores = (final @ all_embs.T).squeeze(0)
            
        # Mask seen items
        seen_indices = set(seq_indices)
        scores[0] = -1e9
        for idx in seen_indices:
            scores[idx] = -1e9
            
        topk_idx = torch.topk(scores, top_k).indices.cpu().numpy()
        
        results = []
        for i, idx in enumerate(topk_idx):
            asin = self.idx2item.get(idx, 'UNKNOWN')
            results.append({
                "rank": i + 1,
                "parent_asin": asin,
                "title": self.get_title(asin)
            })
            
        return results
        
    def predict_cold(self, parent_asin, top_k=5):
        if self.retriever is None:
            raise RuntimeError("Cold Start Retriever is not initialized.")
            
        recs_df = self.retriever.find_similar_items(parent_asin, k=top_k)
        if isinstance(recs_df, str):
            raise ValueError(recs_df) # item not found error
            
        results = []
        for _, row in recs_df.iterrows():
            results.append({
                "rank": int(row['rank']),
                "parent_asin": row['parent_asin'],
                "title": row['title'],
                "score": float(row['similarity_score'])
            })
            
        return results

# Singleton instance
engine = RecommendationEngine()
