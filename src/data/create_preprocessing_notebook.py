import json
import os

def create_notebook():
    notebook = {
     "cells": [
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "# Step 4: Data Preprocessing & Feature Engineering\n",
        "\n",
        "In this notebook, we interactively explore the preprocessing steps implemented in our `src/` scripts. We will:\n",
        "1. Apply the 5-core filter to our review data.\n",
        "2. Generate Text Embeddings for items using `Sentence Transformers`.\n",
        "3. Generate Image Embeddings for items using OpenAI's `CLIP`."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "import pandas as pd\n",
        "import numpy as np\n",
        "import torch\n",
        "import os\n",
        "import requests\n",
        "from io import BytesIO\n",
        "from PIL import Image\n",
        "from sentence_transformers import SentenceTransformer\n",
        "from transformers import CLIPProcessor, CLIPModel\n",
        "\n",
        "RAW_DIR = os.path.abspath('../data/raw')\n",
        "REVIEWS_PATH = os.path.join(RAW_DIR, 'reviews_All_Beauty.parquet')\n",
        "META_PATH = os.path.join(RAW_DIR, 'meta_All_Beauty.parquet')"
       ]
      },
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 1. Sequential Data Filtering (5-core)\n",
        "Let's load the reviews and filter out users with less than 5 interactions."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "reviews = pd.read_parquet(REVIEWS_PATH)\n",
        "print(f\"Initial reviews: {len(reviews)} | Unique users: {reviews['user_id'].nunique()}\")\n",
        "\n",
        "user_counts = reviews['user_id'].value_counts()\n",
        "valid_users = user_counts[user_counts >= 5].index\n",
        "\n",
        "filtered_reviews = reviews[reviews['user_id'].isin(valid_users)]\n",
        "print(f\"Filtered reviews: {len(filtered_reviews)} | Unique users: {filtered_reviews['user_id'].nunique()}\")\n",
        "\n",
        "display(filtered_reviews.head())"
       ]
      },
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 2. Text Feature Engineering (Sentence Transformers)\n",
        "We'll take a small sample of items and convert their Title + Description into 384-dimensional dense vectors."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "meta = pd.read_parquet(META_PATH).drop_duplicates(subset=['parent_asin'])\n",
        "sample_meta = meta.head(5).copy()\n",
        "\n",
        "# Concatenate title and description\n",
        "titles = sample_meta['title'].fillna('').astype(str)\n",
        "descriptions = sample_meta['description'].apply(lambda x: \" \".join(x) if isinstance(x, np.ndarray) else str(x))\n",
        "texts = (titles + \". \" + descriptions).tolist()\n",
        "\n",
        "print(\"Sample Text:\")\n",
        "print(texts[0][:200] + \"...\")\n",
        "\n",
        "device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
        "text_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)\n",
        "text_embeddings = text_model.encode(texts)\n",
        "\n",
        "print(f\"\\nGenerated {len(text_embeddings)} text embeddings. Shape of each embedding: {text_embeddings[0].shape}\")"
       ]
      },
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 3. Visual Feature Engineering (CLIP)\n",
        "Now let's use OpenAI's CLIP model to generate visual embeddings. We'll download the image for the first item and process it."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "def get_image_url(image_list):\n",
        "    if not image_list or len(image_list) == 0: return None\n",
        "    first_img = image_list[0]\n",
        "    for key in ['hi_res', 'large', 'thumb']:\n",
        "        if first_img.get(key): return first_img[key]\n",
        "    return None\n",
        "\n",
        "sample_url = get_image_url(sample_meta.iloc[0]['images'])\n",
        "print(f\"Fetching image from: {sample_url}\")\n",
        "\n",
        "response = requests.get(sample_url)\n",
        "img = Image.open(BytesIO(response.content)).convert(\"RGB\")\n",
        "display(img.resize((200, 200)))\n",
        "\n",
        "# Load CLIP\n",
        "clip_model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device)\n",
        "clip_processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')\n",
        "\n",
        "inputs = clip_processor(images=[img], return_tensors=\"pt\").to(device)\n",
        "with torch.no_grad():\n",
        "    image_features = clip_model.get_image_features(**inputs)\n",
        "    image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)\n",
        "\n",
        "print(f\"Generated visual embedding. Shape: {image_features.shape}\")"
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
       "codemirror_mode": {
        "name": "ipython",
        "version": 3
       },
       "file_extension": ".py",
       "mimetype": "text/x-python",
       "name": "python",
       "nbconvert_exporter": "python",
       "pygments_lexer": "ipython3",
       "version": "3.8.0"
      }
     },
     "nbformat": 4,
     "nbformat_minor": 4
    }
    
    os.makedirs('notebooks', exist_ok=True)
    with open('notebooks/02-preprocessing.ipynb', 'w') as f:
        json.dump(notebook, f, indent=1)

if __name__ == "__main__":
    create_notebook()
    print("Notebook created successfully at notebooks/02-preprocessing.ipynb")
