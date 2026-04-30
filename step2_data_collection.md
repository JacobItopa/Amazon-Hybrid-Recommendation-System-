# Step 2: Data Collection & Integration

**Project:** Amazon Hybrid Recommendation System  
**Date:** 2026-04-29  
**Status:** 🚧 In Progress

---

## 1. Directory Structure Setup

Before handling any data, we need to set up the robust `cookiecutter` inspired directory structure defined in our initial plan. 

The structure will look like this:
```text
my_ml_project/
├── data/
│   ├── raw/           # The original, immutable raw data dumps. NEVER edit these.
│   ├── interim/       # Intermediate data that has been partially transformed.
│   ├── processed/     # The final, clean datasets ready for modeling.
│   └── external/      # Any external data from third-party sources or APIs.
├── models/            # Trained and serialized models.
├── notebooks/         # Jupyter notebooks used for EDA and experiments.
├── references/        # Documentation.
├── reports/           # Generated analysis artifacts.
│   └── figures/
├── src/               # The actual production-ready source code.
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   ├── features/
│   ├── models/
│   └── visualization/
```

> **Status:** ✅ Directory structure successfully created.

---

## 2. Dataset Acquisition & Integration

### 2.1 Identify Data Sources
The primary data source identified for this project is the **Amazon Reviews 2023** dataset provided by the McAuley Lab at UCSD (hosted on Hugging Face). 
We have chosen the **`All_Beauty`** category from this dataset. 

For the hybrid system (Cold Start Content + Sequential User History), we require two specific data files from this source:
1. **Review Data (User-Item interactions):** This contains the sequence of what users bought/reviewed and when. Required for training the SASRec sequential model.
2. **Meta Data (Item details):** This contains the product titles, descriptions, categories, and image URLs. Required for creating the content-based embeddings (Sentence Transformers + CLIP) for the Cold Start phase.

### 2.2 Data Governance & Compliance
Before extracting and using the data, the following compliance checks are acknowledged:
- **Data Privacy (PII):** The Amazon 2023 dataset is pre-anonymised by the researchers. Users are represented by opaque alphanumeric IDs (e.g., `AGKHLEW2SOWHNMFQIJGBECAF7INQ`) rather than real names or emails.
- **Usage Rights:** The dataset is publicly available for research and academic purposes. As this is an offline portfolio project simulating a real-world MLOps pipeline, usage complies with standard academic/research fair use.

### 2.3 Extract and Gather
**Current Status:** The provided `archive.zip` contained metadata scripts and mappings (`asin2category.json`), but not the raw `.jsonl` files for the `All_Beauty` category.

> **Action Taken:** We have created a script at `src/data/download_data.py` that will download the raw `All_Beauty` category files directly from the Hugging Face repository into the `data/raw/` directory.

#### Running the Download
To acquire the data, run:
```bash
python src/data/download_data.py
```
*(Note: The `All_Beauty` dataset is well under 1GB and should download in just a minute or two).*

---

## 3. Data Integration & Validation

Once the data is fully downloaded, we will write a notebook (`notebooks/01-data-validation.ipynb`) to perform a quick sanity check:
- **File integrity:** Read the first few JSON lines to verify structure.
- **Column validation:** Do we have the `timestamp`, `user_id`, `item_id` in the reviews, and `title`, `description`, `images` in the metadata?

---

*Next Action:* You can run `python src/data/download_data.py` locally to get the data, or let me know if you want me to write the data validation notebook (`notebooks/01-data-validation.ipynb`) to inspect the data once you have downloaded it.

