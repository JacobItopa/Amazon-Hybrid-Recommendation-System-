import json
import os

def create_notebook():
    notebook = {
     "cells": [
      # ── Title ──────────────────────────────────────────────────────────────
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "# Step 6: Evaluation & End-to-End Pipeline Demo\n",
        "\n",
        "This notebook demonstrates the complete **Amazon Hybrid Recommendation System** working end-to-end.\n\n",
        "| Scenario | Model | Description |\n",
        "|----------|-------|-------------|\n",
        "| **Warm User** | SASRec (Transformer) | Personalised next-item recommendations from purchase history |\n",
        "| **Cold Start** | Sentence Transformers + NearestNeighbors | Semantic similarity for new items with zero reviews |\n",
        "| **Quantitative Eval** | Offline metrics | HitRate@10 and NDCG@10 vs random baseline |"
       ]
      },
      # ── Cell 1: imports & paths ────────────────────────────────────────────
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "# The project is installed as an editable package (`pip install -e .`)\n",
        "# so src.* imports resolve natively — no sys.path hacks needed.\n",
        "import os\n",
        "import torch\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "\n",
        "from src.data.dataset   import build_mappings\n",
        "from src.models.sasrec  import SASRec\n",
        "from src.models.retrieval import ColdStartRetriever\n",
        "from src.models.evaluate  import evaluate\n",
        "\n",
        "# All paths relative to the project root\n",
        "_ROOT_DIR     = os.path.abspath('..')   # notebooks/ -> project root\n",
        "PROCESSED_DIR = os.path.join(_ROOT_DIR, 'data', 'processed')\n",
        "MODELS_DIR    = os.path.join(_ROOT_DIR, 'models')\n",
        "RAW_DIR       = os.path.join(_ROOT_DIR, 'data', 'raw')\n",
        "\n",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
        "print(f'Device: {device}')\n",
        "print(f'Processed data : {PROCESSED_DIR}')\n",
        "print(f'Model weights  : {MODELS_DIR}')"
       ]
      },
      # ── Cell 2: load assets ────────────────────────────────────────────────
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": ["## 1. Load All Assets\n",
                  "Builds ID mappings, loads DataFrames, and initialises the SASRec model."]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "TRAIN_PATH  = os.path.join(PROCESSED_DIR, 'train.parquet')\n",
        "VAL_PATH    = os.path.join(PROCESSED_DIR, 'val.parquet')\n",
        "TEST_PATH   = os.path.join(PROCESSED_DIR, 'test.parquet')\n",
        "WEIGHTS     = os.path.join(MODELS_DIR,    'sasrec_weights.pth')\n",
        "META_PATH   = os.path.join(RAW_DIR,       'meta_All_Beauty.parquet')\n",
        "EMBED_PATH  = os.path.join(PROCESSED_DIR, 'text_embeddings.parquet')\n",
        "\n",
        "# ── 1a. Build item / user index maps ──────────────────────────────────────\n",
        "print('Building ID mappings...')\n",
        "user2idx, item2idx = build_mappings(TRAIN_PATH, VAL_PATH, TEST_PATH)\n",
        "idx2item = {v: k for k, v in item2idx.items()}\n",
        "num_items = len(item2idx)\n",
        "print(f'  Users: {len(user2idx):,}  |  Items: {num_items:,}')\n",
        "\n",
        "# ── 1b. Load interaction data ─────────────────────────────────────────────\n",
        "print('Loading interaction data...')\n",
        "train_df = pd.read_parquet(TRAIN_PATH)\n",
        "test_df  = pd.read_parquet(TEST_PATH)\n",
        "meta_df  = pd.read_parquet(META_PATH).drop_duplicates('parent_asin')\n",
        "print(f'  Train rows: {len(train_df):,}  |  Test rows: {len(test_df):,}')\n",
        "\n",
        "# Helper to look up an item title\n",
        "def get_title(asin):\n",
        "    row = meta_df.loc[meta_df['parent_asin'] == asin, 'title']\n",
        "    return row.values[0][:90] if len(row) > 0 else asin\n",
        "\n",
        "# ── 1c. Load SASRec model ─────────────────────────────────────────────────\n",
        "print('Loading SASRec...')\n",
        "model = SASRec(num_items=num_items).to(device)\n",
        "if os.path.exists(WEIGHTS):\n",
        "    model.load_state_dict(torch.load(WEIGHTS, map_location=device))\n",
        "    model.eval()\n",
        "    print(f'  Loaded weights from: {WEIGHTS}')\n",
        "else:\n",
        "    print(f'  WARNING: No weights at {WEIGHTS} — run src/models/train.py first')"
       ]
      },
      # ── Cell 3: Warm recommendation ────────────────────────────────────────
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 2. Scenario 1: Sequential Recommendation (Warm User)\n",
        "\n",
        "We pick a real user from the test set, feed their purchase history into **SASRec**, and inspect its top-10 predictions.\n",
        "The last row shows whether the model's top-10 included the user's *actual* next purchase (a Hit)."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "MAXLEN = 50\n",
        "\n",
        "# ── Pick sample user ──────────────────────────────────────────────────────\n",
        "sample_user    = test_df['user_id'].iloc[0]\n",
        "true_next_asin = test_df.loc[test_df['user_id'] == sample_user, 'parent_asin'].iloc[0]\n",
        "\n",
        "history_asins  = train_df.loc[train_df['user_id'] == sample_user, 'parent_asin'].tolist()\n",
        "\n",
        "print(f'User ID : {sample_user}')\n",
        "print(f'History ({len(history_asins)} items):')\n",
        "for asin in history_asins:\n",
        "    print(f'  {asin}  →  {get_title(asin)}')\n",
        "\n",
        "# ── Build padded sequence ─────────────────────────────────────────────────\n",
        "seq_idx = [item2idx[a] for a in history_asins if a in item2idx]\n",
        "seq_idx = seq_idx[-MAXLEN:]\n",
        "padded  = [0] * (MAXLEN - len(seq_idx)) + seq_idx\n",
        "\n",
        "seq_tensor = torch.tensor([padded], dtype=torch.long, device=device)\n",
        "\n",
        "# ── Score all catalog items ───────────────────────────────────────────────\n",
        "with torch.no_grad():\n",
        "    seq_emb  = model(seq_tensor)         # (1, MAXLEN, hidden)\n",
        "    final    = seq_emb[:, -1, :]         # (1, hidden)\n",
        "    all_embs = model.item_emb.weight     # (num_items+1, hidden)\n",
        "    scores   = (final @ all_embs.T).squeeze(0).clone()  # clone to allow in-place\n",
        "\n",
        "# Mask padding token + seen items\n",
        "scores[0] = -1e9\n",
        "for idx in set(seq_idx):\n",
        "    scores[idx] = -1e9\n",
        "\n",
        "top10_idx   = torch.topk(scores, 10).indices.cpu().tolist()\n",
        "top10_asins = [idx2item.get(i, 'UNKNOWN') for i in top10_idx]\n",
        "\n",
        "print('\\n--- TOP 10 RECOMMENDATIONS ---')\n",
        "for rank, asin in enumerate(top10_asins, 1):\n",
        "    hit_marker = '  ✅ HIT' if asin == true_next_asin else ''\n",
        "    print(f'  {rank:2d}. {get_title(asin)}{hit_marker}')\n",
        "\n",
        "print(f'\\n--- ACTUAL NEXT PURCHASE ---')\n",
        "print(f'  {get_title(true_next_asin)}')\n",
        "print(f'  Hit@10: {true_next_asin in top10_asins}')"
       ]
      },
      # ── Cell 4: Cold-start ─────────────────────────────────────────────────
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 3. Scenario 2: Cold Start — New Item Recommendation\n",
        "\n",
        "A brand-new seller lists a product with **zero reviews**. SASRec cannot help here because there is no interaction history.\n",
        "Instead, our **ColdStartRetriever** uses the item's text description to find the 5 most semantically similar products in the catalog — instantly.\n"
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "if os.path.exists(EMBED_PATH):\n",
        "    print('Loading ColdStartRetriever...')\n",
        "    retriever = ColdStartRetriever(EMBED_PATH, META_PATH)\n",
        "\n",
        "    # Use item at index 500 as our mock 'new' product\n",
        "    cold_asin  = retriever.data['parent_asin'].iloc[500]\n",
        "    cold_title = retriever.data['title'].iloc[500]\n",
        "\n",
        "    print(f'\\n[NEW ITEM]')\n",
        "    print(f'  ASIN  : {cold_asin}')\n",
        "    print(f'  Title : {cold_title[:100]}')\n",
        "\n",
        "    recs = retriever.find_similar_items(cold_asin, k=5)\n",
        "    print('\\n--- TOP 5 SIMILAR ITEMS ---')\n",
        "    for _, r in recs.iterrows():\n",
        "        print(f\"  {int(r['rank'])}. [sim={r['similarity_score']:.3f}] {r['title'][:80]}\")\n",
        "else:\n",
        "    print(f'⚠  Embeddings not found at {EMBED_PATH}')\n",
        "    print('   Run: python src/features/build_text_features.py')"
       ]
      },
      # ── Cell 5: Quantitative eval ──────────────────────────────────────────
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 4. Quantitative Evaluation — HitRate@10 & NDCG@10\n",
        "\n",
        "The standard offline evaluation protocol for sequential recommendation:\n",
        "- For each of the **1,620 test users**, pair their true next item with **100 random negatives**.\n",
        "- Score all 101 candidates with SASRec and check whether the true item lands in the **top 10**.\n",
        "\n",
        "Random-chance baseline: `10 / 101 = 9.90%`.\n"
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "if os.path.exists(WEIGHTS):\n",
        "    print('Running full evaluation (this may take ~1 minute)...')\n",
        "    hr, ndcg = evaluate(model, test_df, train_df, item2idx, device, k=10)\n",
        "\n",
        "    random_hr = 10 / 101\n",
        "    lift = (hr - random_hr) / random_hr * 100\n",
        "\n",
        "    print()\n",
        "    print('=' * 44)\n",
        "    print(f'  HitRate@10  :  {hr:.4f}   ({hr*100:.2f}%)')\n",
        "    print(f'  NDCG@10     :  {ndcg:.4f}')\n",
        "    print(f'  Random baseline HitRate@10 = {random_hr*100:.2f}%')\n",
        "    print(f'  Relative lift over random  = +{lift:.1f}%')\n",
        "    print('=' * 44)\n",
        "else:\n",
        "    print('⚠  Model weights not found. Run: python src/models/train.py')"
       ]
      }
     ],
     "metadata": {
      "kernelspec": {
       "display_name": "Python 3",
       "language": "python",
       "name": "python3"
      },
      "language_info": {
       "codemirror_mode": {"name": "ipython", "version": 3},
       "file_extension": ".py",
       "mimetype": "text/x-python",
       "name": "python",
       "pygments_lexer": "ipython3",
       "version": "3.11.0"
      }
     },
     "nbformat": 4,
     "nbformat_minor": 5
    }

    os.makedirs('notebooks', exist_ok=True)
    with open('notebooks/03-evaluation.ipynb', 'w') as f:
        json.dump(notebook, f, indent=1)

if __name__ == "__main__":
    create_notebook()
    print("Notebook created at notebooks/03-evaluation.ipynb")
