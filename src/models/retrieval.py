import pandas as pd
import numpy as np
import os
from sklearn.neighbors import NearestNeighbors

class ColdStartRetriever:
    def __init__(self, embeddings_path, metadata_path):
        """
        Initializes the retriever by loading the item embeddings and fitting a NearestNeighbors model.
        """
        print(f"Loading text embeddings from {embeddings_path}...")
        self.emb_df = pd.read_parquet(embeddings_path)
        
        print(f"Loading item metadata from {metadata_path}...")
        self.meta_df = pd.read_parquet(metadata_path).drop_duplicates(subset=['parent_asin'])
        
        # Merge to ensure alignment
        self.data = pd.merge(self.emb_df, self.meta_df[['parent_asin', 'title', 'main_category']], on='parent_asin', how='inner')
        
        # Extract the embeddings array
        # self.data['text_embedding'] is a column of numpy arrays/lists
        X = np.vstack(self.data['text_embedding'].values)
        
        print(f"Fitting NearestNeighbors model on {len(X)} items...")
        # metric='cosine' is identical to Cosine Similarity when vectors are normalized,
        # but sklearn's NearestNeighbors uses distance, so lower is better.
        self.nn_model = NearestNeighbors(n_neighbors=10, metric='cosine', algorithm='brute')
        self.nn_model.fit(X)
        print("Model ready!")
        
    def find_similar_items(self, item_id, k=5):
        """
        Given a parent_asin, returns the top k most similar items.
        """
        if item_id not in self.data['parent_asin'].values:
            return f"Error: Item {item_id} not found."
            
        # Get the index of the item
        idx = self.data[self.data['parent_asin'] == item_id].index[0]
        query_vector = self.data.loc[idx, 'text_embedding'].reshape(1, -1)
        
        # Query the model
        distances, indices = self.nn_model.kneighbors(query_vector, n_neighbors=k+1)
        
        # The first result is always the item itself (distance 0), so we slice [1:]
        similar_indices = indices[0][1:]
        similar_distances = distances[0][1:]
        
        results = []
        for rank, (i, dist) in enumerate(zip(similar_indices, similar_distances)):
            row = self.data.iloc[i]
            results.append({
                'rank': rank + 1,
                'parent_asin': row['parent_asin'],
                'title': row['title'],
                'similarity_score': 1.0 - dist  # Convert cosine distance back to similarity
            })
            
        return pd.DataFrame(results)

if __name__ == "__main__":
    EMBEDDINGS_PATH = os.path.abspath('../data/processed/text_embeddings.parquet')
    META_PATH = os.path.abspath('../data/raw/meta_All_Beauty.parquet')
    
    if os.path.exists(EMBEDDINGS_PATH):
        retriever = ColdStartRetriever(EMBEDDINGS_PATH, META_PATH)
        
        # Test it on a random item
        sample_item = retriever.data['parent_asin'].iloc[0]
        sample_title = retriever.data['title'].iloc[0]
        
        print(f"\n--- QUERY ITEM ---")
        print(f"ID: {sample_item}")
        print(f"Title: {sample_title}")
        
        print("\n--- TOP 5 RECOMMENDATIONS ---")
        recs = retriever.find_similar_items(sample_item, k=5)
        display_df = recs[['rank', 'title', 'similarity_score']]
        print(display_df.to_string(index=False))
    else:
        print(f"Embeddings file not found at {EMBEDDINGS_PATH}. Please run src/features/build_text_features.py first.")
