import json
import os

def create_notebook():
    notebook = {
     "cells": [
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "# Step 3: Exploratory Data Analysis (All_Beauty)\n",
        "\n",
        "In this notebook, we will explore the `All_Beauty` dataset downloaded in Step 2. Our goals are:\n",
        "1. Verify the integrity of the data.\n",
        "2. Understand user and item interaction distributions (vital for our sequential model).\n",
        "3. Inspect metadata completeness for our cold-start content model."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "import pandas as pd\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "import os\n",
        "import sys\n",
        "\n",
        "# Add src to path to import our visualization scripts\n",
        "sys.path.append(os.path.abspath('../src'))\n",
        "from visualization.visualize import plot_distribution, plot_missing_values\n",
        "\n",
        "sns.set_theme(style=\"whitegrid\")\n",
        "\n",
        "# Paths to our downloaded data\n",
        "RAW_DIR = os.path.abspath('../data/raw')\n",
        "REVIEWS_PATH = os.path.join(RAW_DIR, 'reviews_All_Beauty.parquet')\n",
        "META_PATH = os.path.join(RAW_DIR, 'meta_All_Beauty.parquet')"
       ]
      },
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 1. Load the Data\n",
        "Let's load the parquet files we downloaded and check their shape."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "print(\"Loading Reviews...\")\n",
        "reviews = pd.read_parquet(REVIEWS_PATH)\n",
        "print(f\"Reviews shape: {reviews.shape}\")\n",
        "\n",
        "print(\"Loading Metadata...\")\n",
        "meta = pd.read_parquet(META_PATH)\n",
        "print(f\"Metadata shape: {meta.shape}\")"
       ]
      },
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 2. Review Data Analysis (Interactions)\n",
        "Our sequential model (SASRec) requires sequences of user interactions. We need to check how many reviews the average user leaves, and how many times the average item is reviewed."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "# Count reviews per user\n",
        "user_counts = reviews['user_id'].value_counts()\n",
        "print(f\"Total unique users: {len(user_counts)}\")\n",
        "print(f\"Average reviews per user: {user_counts.mean():.2f}\")\n",
        "\n",
        "plot_distribution(\n",
        "    series=user_counts,\n",
        "    title=\"Distribution of Reviews per User (Log Scale)\",\n",
        "    xlabel=\"Number of Reviews\",\n",
        "    ylabel=\"Number of Users\",\n",
        "    bins=50,\n",
        "    log_scale=True\n",
        ")"
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "# Count reviews per item\n",
        "item_counts = reviews['parent_asin'].value_counts()\n",
        "print(f\"Total unique items in reviews: {len(item_counts)}\")\n",
        "print(f\"Average reviews per item: {item_counts.mean():.2f}\")\n",
        "\n",
        "plot_distribution(\n",
        "    series=item_counts,\n",
        "    title=\"Distribution of Reviews per Item (Log Scale)\",\n",
        "    xlabel=\"Number of Reviews\",\n",
        "    ylabel=\"Number of Items\",\n",
        "    bins=50,\n",
        "    log_scale=True\n",
        ")"
       ]
      },
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## 3. Metadata Analysis (Cold-Start Content)\n",
        "Our content-based cold-start model relies on product metadata (titles, descriptions, images). We need to see how much of this data is missing."
       ]
      },
      {
       "cell_type": "code",
       "execution_count": None,
       "metadata": {},
       "outputs": [],
       "source": [
        "plot_missing_values(meta, title=\"Missing Values in Item Metadata\")\n",
        "\n",
        "print(\"Sample Metadata row:\")\n",
        "display(meta.head(1))"
       ]
      },
      {
       "cell_type": "markdown",
       "metadata": {},
       "source": [
        "## Next Steps (Step 4: Preprocessing)\n",
        "Based on the EDA above, we will likely need to:\n",
        "1. **Filter Users:** Remove users with < 5 interactions (they don't provide enough history for a sequential model).\n",
        "2. **Handle Missing Meta:** Decide how to impute missing text features for the cold-start model."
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
    with open('notebooks/01-eda-all-beauty.ipynb', 'w') as f:
        json.dump(notebook, f, indent=1)

if __name__ == "__main__":
    create_notebook()
    print("Notebook created successfully at notebooks/01-eda-all-beauty.ipynb")
