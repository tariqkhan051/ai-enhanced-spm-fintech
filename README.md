# AI-Enhanced Software Project Management in FinTech
### Balancing Speed, Reliability, and Risk with Machine Learning & Streamlit Dashboard

This repository contains the source code developed for the MS thesis **"AI-Enhanced Software Project Management in Fintech: Balancing Speed, Reliability, and Risk in Rapid Development Cycles."**  
The project integrates machine learning models with an interactive dashboard to help project managers monitor **speed**, **reliability**, and **risk** in software development workflows.

---

## 🚀 Features

- **Automated Dataset Fetching (D1–D10)**  
  Downloads datasets from Kaggle, GitHub, GH Archive, PROMISE repository, and local git repos.  
  Includes **resumable downloads**, **retry logic**, and **checkpoint-based recovery**.

- **Data Preprocessing Pipeline**  
  Cleans and transforms all 10 datasets (public + optional company repo + GitLab metadata).

- **Machine Learning Models (RF / DT / GBM)**  
  - Sprint performance prediction (Speed — D3, D5)  
  - Defect prediction (Reliability — Trained on D1, externally validated on D7 PROMISE)  
  - CI/CD failure prediction (Risk — D4)  
  - Bug-fix commit classification (D9, D10)  
  Generates confusion matrices, ROC curves, feature importance plots, and cross-validated metrics (balanced accuracy, MCC, F1, AUC).

- **Interactive Dashboard (Streamlit)**  
  Real-time visualization of:
  - Project health KPIs across all datasets  
  - Predictive alert system (RED / AMBER / GREEN severity tiers)  
  - Automated recommendations from feature importance analysis  
  - Side-by-side RF vs DT vs GBM model comparison  
  - ROC curve overlays per dataset  
  - Dedicated Company Repo (D10) analysis tab  
  - Sidebar controls: threshold sliders, dataset status, download buttons  

- **Optional Organizational Data Integration**  
  Scripts available for fetching anonymized GitLab issues & pipelines.

---

## 📊 Datasets

| ID  | Name                        | Source            | Domain        |
|-----|-----------------------------|-------------------|---------------|
| D1  | Software Defect Prediction  | Kaggle            | Reliability   |
| D2  | GitHub Issues               | Kaggle            | Risk/Reliability |
| D3  | Agile Project Dataset 2024  | Kaggle            | Speed         |
| D4  | CI/CD Pipeline Logs         | Kaggle            | Risk          |
| D5  | Sprint Velocity             | GitHub (zip)      | Speed         |
| D6  | Finance Dataset (FinTech)   | Kaggle            | Domain context|
| D7  | PROMISE Defects (CM1–PC1)   | PROMISE repo      | Reliability   |
| D8  | GH Archive Sample           | gharchive.org     | Activity      |
| D9  | FinTech GitHub Repos        | GitHub API        | Risk/Speed    |
| D10 | FinTech Company Code Repo   | Local git log     | Risk/Speed    |

---

## 📁 Repository Structure

```
/code
    fetch_datasets.py           # Download all datasets (resumable, with retries)
    preprocess_data.py          # Clean & transform raw → processed datasets
    ml_modeling.py              # Train RF / DT / GBM models, save results
    dashboard.py                # Streamlit interactive dashboard
    fetch_gitlab_issues.py      # Optional: fetch GitLab issues
    fetch_gitlab_pipelines.py   # Optional: fetch GitLab pipeline data
    requirements.txt            # Python dependencies
    pre-req.txt                 # System prerequisites

/data
    raw/                        # Raw downloaded datasets (D1–D10)
    processed/                  # Preprocessed CSVs ready for modeling
    results/                    # Model outputs and figures
    figures/                    # Generated plots

/documents
    (thesis documents and references)

README.md
```

---

## 🔧 Setup

### 1. Clone the repository

```bash
git clone https://github.com/tariqkhan051/ai-enhanced-spm-fintech.git
cd ai-enhanced-spm-fintech
```

### 2. Install dependencies

```bash
pip install -r code/requirements.txt
```

### 3. Fetch datasets

```bash
python code/fetch_datasets.py [OPTIONS]
```

**Options:**

| Flag                  | Description                                          |
|-----------------------|------------------------------------------------------|
| `--skip-kaggle`       | Skip Kaggle downloads (D1–D4, D6)                   |
| `--skip-gharchive`    | Skip GH Archive download (D8) — large bandwidth     |
| `--github-token TOKEN`| GitHub PAT (raises API rate limit to 5,000/hr)       |
| `--repo-config PATH`  | Path to `repo_config.json` for multi-repo D10 extraction |
| `--company-repo PATH` | Path to local company git repo for D10 (legacy single-repo) |
| `--max-retries N`     | Max retries per download (default: 3)                |
| `--retry-failed`      | Retry only previously failed datasets from checkpoint|
| `--reset-checkpoint`  | Clear checkpoint file and start fresh                |

**Multi-Repo Extraction (D10):** By using `--repo-config code/repo_config.json`, the script extracts commits from multiple local repositories. It supports branch/tag-aware extraction and automatically deduplicates commits (using SHA) while preserving branch attribution.

**Resumability:** Downloads are checkpointed to `fetch_checkpoint.json`. If interrupted, simply rerun the same command — completed datasets and sub-items are skipped automatically.

### 4. Run preprocessing

```bash
python code/preprocess_data.py
```

### 5. Train models

```bash
python code/ml_modeling.py
```

### 6. Launch dashboard

```bash
streamlit run code/dashboard.py
```

---

## 🔐 Important Notes

- No confidential or proprietary data is included.
- Do not commit GitLab tokens, GitHub tokens, or sensitive files.
- Organizational data (D10) must remain local and anonymized.
- The company repo extraction collects only commit metadata (hash, date, author, stats) — no source code.

---

## 📘 Related Thesis Work

This repository supports the MS thesis submitted to:  
**FAST – National University of Computer & Emerging Sciences**

---

## 📄 License

Academic and educational use only.
