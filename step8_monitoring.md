# Step 8: Monitoring & Maintenance

**Project:** Amazon Hybrid Recommendation System  
**Category:** All_Beauty  
**Status:** ✅ Strategy Defined

---

## 1. Goal Description

A deployed model starts degrading the moment it goes into production because the real world constantly changes. Step 8 defines the strategy to detect and respond to this degradation before it impacts users.

---

## 2. What We Monitor

### 2.1 System Metrics (Infrastructure)
These are already implemented in `src/api/main.py` via the HTTP middleware:

| Metric | Tool | Alert Threshold |
|--------|------|----------------|
| **API Latency** | Middleware logs (ms per request) | > 500ms avg |
| **Error Rate** | Log 4xx/5xx count | > 2% of requests |
| **Uptime** | Docker healthcheck `GET /health` | Any failure |

**Implementation:** The FastAPI middleware logs every request with its latency. In production, these logs would be streamed to a service like **Google Cloud Logging** or **Datadog** and trigger alerts via PagerDuty.

---

### 2.2 Data Drift (Input Distribution Shift)
Data drift happens when the incoming requests start looking different from the training data — e.g. if new product categories start appearing, or a viral trend completely changes what Beauty customers are buying.

**Detection Strategy:**
- **Item Coverage:** Track the % of incoming `parent_asin` values in requests that exist in our training catalog. If >10% of requested items are unseen, it signals we need a catalog refresh.
- **User Activity Distribution:** Weekly comparison of request volume per-user using KL Divergence against the training distribution.

**Response:** Trigger an automated re-download of the latest Amazon Review data and a model retraining pipeline.

---

### 2.3 Concept Drift (Model Quality Degradation)
Concept drift happens when the *relationship* between inputs and outputs changes — e.g., if consumer tastes shift such that what users bought in sequence no longer predicts what they will buy next.

**Detection Strategy:**
- **Implicit Feedback (Online):** In production, track the **Click-Through Rate (CTR)** and **Add-to-Cart Rate** of recommended items. A meaningful drop (>5% relative decline over 2 weeks) indicates concept drift.
- **Offline (Simulated):** Monthly re-evaluation of the model on new holdout data. If HitRate@10 drops more than 2 percentage points below our baseline (14.63%), trigger retraining.

---

### 2.4 Model Staleness
Even without drift, a static model misses new items entirely (a fundamental limitation we solved with the Cold Start module). The SASRec model itself should be retrained regularly to incorporate new user interactions.

**Retraining Schedule:**
| Trigger | Action |
|---------|--------|
| Weekly (scheduled) | Re-run `make_dataset.py` + `train.py` on latest data |
| Data drift alert | Re-download, re-process, retrain |
| Concept drift alert | Retrain + consider architecture changes |

---

## 3. Automated Retraining Pipeline (GitHub Actions)

A CI/CD/CT workflow can automate the retraining cycle:

```yaml
# .github/workflows/retrain.yml (example)
name: Weekly Model Retraining

on:
  schedule:
    - cron: '0 2 * * 0'   # Every Sunday at 2am

jobs:
  retrain:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Setup Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.11'
      - name: Install Dependencies
        run: pip install -r requirements.txt
      - name: Run Dataset Creation
        run: python src/data/make_dataset.py
      - name: Train Model
        run: python src/models/train.py
      - name: Evaluate Model
        run: python src/models/evaluate.py
      - name: Deploy Updated Container
        run: |
          docker build -t recsys-api .
          # Push to registry and redeploy
```

---

## 4. Summary

| Monitoring Layer | Tool | Cadence |
|-----------------|------|---------|
| API Latency & Errors | FastAPI Middleware → Cloud Logging | Real-time |
| Item Coverage Drift | Custom script comparing catalog | Weekly |
| Model Quality (HitRate) | `evaluate.py` on holdout | Monthly |
| Automated Retraining | GitHub Actions scheduled workflow | Weekly |
