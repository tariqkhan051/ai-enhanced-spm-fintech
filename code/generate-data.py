"""
Fetch all datasets for:
AI-Enhanced Software Project Management in Fintech:
Balancing Speed, Reliability, and Risk in Rapid Development Cycles

This script:
- Downloads selected Kaggle datasets (D1, D2, D3, D4, D6)
- Downloads Agile Scrum Sprint Velocity dataset from GitHub (D5)
- Organizes everything under data/raw/<dataset_id>/

Run:
    python fetch_datasets.py
"""

import os
from pathlib import Path
import zipfile
import io
import requests

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False
    print("[WARN] kaggle package not installed. Run: pip install kaggle")


# -------------------------
# Configuration
# -------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"

# Kaggle datasets: (slug, local_folder, description)
KAGGLE_DATASETS = [
    # D1: Software Defect Prediction
    ("semustafacevik/software-defect-prediction", "D1_software_defect_prediction"),

    # D2: GitHub Issues
    ("davidshinn/github-issues", "D2_github_issues"),

    # D3: Agile Project Dataset 2024
    ("digrok/agile-project-dataset-2024", "D3_agile_project_2024"),

    # D4: AI-Driven CI/CD Pipeline Logs
    ("rahuljangir78/ai-driven-cicd-pipeline-logs-dataset", "D4_cicd_pipeline_logs"),

    # D6: Finance Dataset for FinTech Applications
    ("s3r1alsh0ck/finance-dataset-for-fintech-applications", "D6_fintech_finance_dataset"),
]

# GitHub dataset: Agile Scrum Sprint Velocity (D5)
GITHUB_DATASETS = [
    {
        "repo": "RandulaKoralage/AgileScrumSprintVelocityDataSet",
        "branch": "master",  # or 'main' if needed
        "folder": "D5_agile_sprint_velocity",
    }
]


# -------------------------
# Helper functions
# -------------------------

def ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Base data dir: {DATA_DIR}")


def init_kaggle_api():
    if not KAGGLE_AVAILABLE:
        raise RuntimeError(
            "kaggle package not installed. Run: pip install kaggle\n"
            "Also ensure Kaggle credentials are configured."
        )

    api = KaggleApi()
    api.authenticate()
    print("[INFO] Kaggle API authenticated.")
    return api


def download_kaggle_datasets(api):
    """Download and unzip all configured Kaggle datasets."""
    for slug, folder in KAGGLE_DATASETS:
        target_dir = DATA_DIR / folder
        target_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Downloading Kaggle dataset '{slug}' into '{target_dir}'...")
        api.dataset_download_files(
            slug,
            path=str(target_dir),
            unzip=True
        )
        print(f"[OK] Kaggle dataset '{slug}' downloaded and extracted.")


def download_github_repo_zip(repo: str, branch: str, folder_name: str):
    """
    Download GitHub repository as zip and extract to a local folder.

    repo: 'owner/repo'
    branch: 'master' or 'main'
    folder_name: local folder under DATA_DIR
    """
    url = f"https://github.com/{repo}/archive/refs/heads/{branch}.zip"
    target_dir = DATA_DIR / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Downloading GitHub repo '{repo}' ({branch}) as zip...")
    resp = requests.get(url)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        z.extractall(target_dir)

    print(f"[OK] GitHub repo '{repo}' extracted into '{target_dir}'.")


def download_github_datasets():
    for cfg in GITHUB_DATASETS:
        download_github_repo_zip(
            repo=cfg["repo"],
            branch=cfg["branch"],
            folder_name=cfg["folder"],
        )


# -------------------------
# Main entry point
# -------------------------

def main():
    ensure_dirs()

    # 1. Kaggle datasets
    try:
        api = init_kaggle_api()
        download_kaggle_datasets(api)
    except Exception as e:
        print(f"[ERROR] Failed to download Kaggle datasets: {e}")

    # 2. GitHub datasets
    try:
        download_github_datasets()
    except Exception as e:
        print(f"[ERROR] Failed to download GitHub datasets: {e}")

    print("\n[DONE] All dataset download steps attempted.")
    print(f"Check '{DATA_DIR}' for downloaded files.")


if __name__ == "__main__":
    main()
