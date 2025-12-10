"""
Preprocessing & Feature Engineering Script
for Thesis:
AI-Enhanced Software Project Management in Fintech:
Balancing Speed, Reliability, and Risk in Rapid Development Cycles

Datasets:
    D1 - Software Defect Prediction (Reliability)
    D2 - GitHub Issues (Risk)
    D3 - Agile Project Dataset 2024 (Speed / Performance)
    D4 - CI/CD Pipeline Logs (Deployment Reliability)
    D5 - Agile Scrum Sprint Velocity (Sprint Speed)
    D6 - Finance Dataset for FinTech Applications (Domain Context)

This script:
    - Loads raw CSV files from data/raw/<folder>
    - Cleans and normalizes basic fields
    - Engineers speed, reliability, and risk-related features
    - Saves processed datasets into data/processed/
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np


# --------------------------------------------------
#  Paths & directory setup
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
#  Helper functions
# --------------------------------------------------

def load_first_csv(folder: Path) -> pd.DataFrame:
    """
    Load the first CSV file found in a given folder.
    This is useful when Kaggle/GitHub extracts multiple files.
    """
    csv_files = list(folder.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in folder: {folder}")
    print(f"[INFO] Loading CSV: {csv_files[0]}")
    return pd.read_csv(csv_files[0])


def safe_to_datetime(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def safe_fillna_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing numeric values with column median (simple, transparent).
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for c in numeric_cols:
        median_val = df[c].median()
        df[c] = df[c].fillna(median_val)
    return df


def add_prefix(df: pd.DataFrame, prefix: str, exclude_cols=None) -> pd.DataFrame:
    """
    Add prefix to all columns except those in exclude_cols.
    Helps avoid name collisions when merging/analyzing.
    """
    if exclude_cols is None:
        exclude_cols = []
    rename_map = {c: f"{prefix}{c}" for c in df.columns if c not in exclude_cols}
    return df.rename(columns=rename_map)


# --------------------------------------------------
#  D1 – Software Defect Prediction Dataset
# --------------------------------------------------

def preprocess_D1():
    folder = RAW_DIR / "D1_software_defect_prediction"
    df = load_first_csv(folder)

    # Basic cleaning
    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = safe_fillna_numeric(df)

    # Try to identify defect label column(s)
    # Common names: 'defect', 'defects', 'Defective', 'bug', 'is_defective'
    label_candidates = [
        c for c in df.columns
        if c.lower() in ["defect", "defects", "defective", "bug", "is_defective"]
    ]
    target_col = label_candidates[0] if label_candidates else None

    if target_col:
        # Convert to binary: 1 = defective, 0 = clean (if not already binary)
        df["reliability_target_defect"] = (df[target_col] > 0).astype(int)
    else:
        # Fallback: no explicit label; this still can be used for unsupervised analysis
        df["reliability_target_defect"] = np.nan

    # Add dataset identifier
    df["source_dataset"] = "D1_defect_prediction"

    out_path = PROCESSED_DIR / "processed_D1_defects.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] D1 processed and saved to {out_path}")


# --------------------------------------------------
#  D2 – GitHub Issues Dataset
# --------------------------------------------------

def preprocess_D2():
    folder = RAW_DIR / "D2_github_issues"
    if not folder.exists():
        print("[WARN] D2 folder not found, skipping D2.")
        return

    df = load_first_csv(folder)
    df = df.drop_duplicates()

    # Convert time fields where available
    for col in ["created_at", "updated_at", "closed_at", "closedAt", "createdAt"]:
        df = safe_to_datetime(df, col)

    # Feature: issue age in days (if created & closed present)
    if "created_at" in df.columns and "closed_at" in df.columns:
        df["issue_age_days"] = (df["closed_at"] - df["created_at"]).dt.total_seconds() / (3600 * 24)
    elif "createdAt" in df.columns and "closedAt" in df.columns:
        df["issue_age_days"] = (df["closedAt"] - df["createdAt"]).dt.total_seconds() / (3600 * 24)
    else:
        df["issue_age_days"] = np.nan

    # Feature: is_bug, is_feature_request based on labels/title (rough heuristic)
    label_cols = [c for c in df.columns if "label" in c.lower()]
    text_cols = [c for c in df.columns if c.lower() in ["title", "body", "description"]]

    def contains_keyword(row, keywords):
        text = ""
        for c in text_cols + label_cols:
            if c in df.columns and isinstance(row.get(c), str):
                text += " " + row[c].lower()
        return any(k in text for k in keywords)

    if text_cols or label_cols:
        df["is_bug_issue"] = df.apply(
            lambda r: int(contains_keyword(r, ["bug", "fix", "error", "crash"])),
            axis=1,
        )
        df["is_feature_request"] = df.apply(
            lambda r: int(contains_keyword(r, ["feature", "enhancement", "improvement"])),
            axis=1,
        )
    else:
        df["is_bug_issue"] = np.nan
        df["is_feature_request"] = np.nan

    # Feature: open vs closed
    if "state" in df.columns:
        df["is_open"] = (df["state"].astype(str).str.lower() == "open").astype(int)
    elif "closed_at" in df.columns:
        df["is_open"] = df["closed_at"].isna().astype(int)
    else:
        df["is_open"] = np.nan

    df["source_dataset"] = "D2_github_issues"

    out_path = PROCESSED_DIR / "processed_D2_issues.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] D2 processed and saved to {out_path}")


# --------------------------------------------------
#  D3 – Agile Project Dataset 2024
# --------------------------------------------------

def preprocess_D3():
    folder = RAW_DIR / "D3_agile_project_2024"
    df = load_first_csv(folder)
    df = df.drop_duplicates()

    # Try to infer sprint-related columns
    # Common: sprint_duration_days, sprint_length, story_points_completed, story_points_planned, etc.
    col_map = {c.lower(): c for c in df.columns}

    sprint_duration_col = None
    for name in ["sprint_duration", "sprint_duration_days", "duration_days", "sprint_length"]:
        if name in col_map:
            sprint_duration_col = col_map[name]
            break

    completed_sp_col = None
    for name in ["story_points_completed", "completed_story_points", "completed_points"]:
        if name in col_map:
            completed_sp_col = col_map[name]
            break

    planned_sp_col = None
    for name in ["story_points_planned", "planned_story_points", "planned_points"]:
        if name in col_map:
            planned_sp_col = col_map[name]
            break

    # Feature: sprint velocity (story points per day)
    if sprint_duration_col and completed_sp_col:
        df["sprint_velocity"] = df[completed_sp_col] / df[sprint_duration_col]
    else:
        df["sprint_velocity"] = np.nan

    # Feature: completion ratio (completed / planned)
    if planned_sp_col and completed_sp_col:
        df["completion_ratio"] = df[completed_sp_col] / df[planned_sp_col].replace(0, np.nan)
    else:
        df["completion_ratio"] = np.nan

    # Feature: speed risk (low completion ratio + high planned load)
    if planned_sp_col:
        df["speed_risk_indicator"] = np.where(
            (df.get("completion_ratio", 0) < 0.8) & (df[planned_sp_col] > df[planned_sp_col].median()),
            1,
            0,
        )
    else:
        df["speed_risk_indicator"] = np.nan

    df["source_dataset"] = "D3_agile_project_2024"

    out_path = PROCESSED_DIR / "processed_D3_agile.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] D3 processed and saved to {out_path}")


# --------------------------------------------------
#  D4 – CI/CD Pipeline Logs
# --------------------------------------------------

def preprocess_D4():
    folder = RAW_DIR / "D4_cicd_pipeline_logs"
    df = load_first_csv(folder)
    df = df.drop_duplicates()

    # Convert timestamps if present
    for col in ["start_time", "end_time", "timestamp"]:
        df = safe_to_datetime(df, col)

    # Feature: pipeline duration
    if "start_time" in df.columns and "end_time" in df.columns:
        df["pipeline_duration_minutes"] = (df["end_time"] - df["start_time"]).dt.total_seconds() / 60.0
    else:
        df["pipeline_duration_minutes"] = np.nan

    # Feature: failure flag
    status_cols = [c for c in df.columns if ("status" in c.lower() or "result" in c.lower())]
    if status_cols:
        status_col = status_cols[0]
        df["is_failed_pipeline"] = df[status_col].astype(str).str.lower().isin(
            ["failed", "error", "broken"]
        ).astype(int)
    else:
        df["is_failed_pipeline"] = np.nan

    # Feature: reliability risk score (basic heuristic)
    # Higher when duration is long AND pipeline fails
    df["cicd_reliability_risk"] = np.where(
        (df["is_failed_pipeline"] == 1)
        & (df["pipeline_duration_minutes"] > df["pipeline_duration_minutes"].median()),
        1,
        0,
    )

    df["source_dataset"] = "D4_cicd_logs"

    out_path = PROCESSED_DIR / "processed_D4_cicd.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] D4 processed and saved to {out_path}")


# --------------------------------------------------
#  D5 – Agile Scrum Sprint Velocity Dataset
# --------------------------------------------------

def preprocess_D5():
    folder = RAW_DIR / "D5_agile_sprint_velocity"
    if not folder.exists():
        print("[WARN] D5 folder not found, skipping D5.")
        return

    df = load_first_csv(folder)
    df = df.drop_duplicates()

    # Try to detect sprint columns
    col_map = {c.lower(): c for c in df.columns}

    story_points_col = None
    for name in ["story_points", "storypoints", "total_story_points"]:
        if name in col_map:
            story_points_col = col_map[name]
            break

    completed_col = None
    for name in ["completed_story_points", "completed_points", "done_story_points"]:
        if name in col_map:
            completed_col = col_map[name]
            break

    # Feature: sprint velocity = completed / total
    if story_points_col and completed_col:
        df["sprint_velocity_ratio"] = df[completed_col] / df[story_points_col].replace(0, np.nan)
    else:
        df["sprint_velocity_ratio"] = np.nan

    # Feature: underperformance flag
    df["underperforming_sprint"] = np.where(df["sprint_velocity_ratio"] < 0.8, 1, 0)

    df["source_dataset"] = "D5_sprint_velocity"

    out_path = PROCESSED_DIR / "processed_D5_sprints.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] D5 processed and saved to {out_path}")


# --------------------------------------------------
#  D6 – Finance / FinTech Context Dataset
# --------------------------------------------------

def preprocess_D6():
    folder = RAW_DIR / "D6_fintech_finance_dataset"
    df = load_first_csv(folder)
    df = df.drop_duplicates()

    # Convert datetime columns
    for col in ["timestamp", "date", "transaction_date"]:
        df = safe_to_datetime(df, col)

    # Simple risk-like features (depends on dataset schema)
    col_map = {c.lower(): c for c in df.columns}

    amount_col = col_map.get("amount") or col_map.get("transaction_amount")
    if amount_col:
        df["high_value_transaction"] = (df[amount_col] > df[amount_col].median()).astype(int)
    else:
        df["high_value_transaction"] = np.nan

    # Domain risk label (if exists)
    risk_label_col = None
    for name in ["fraud", "is_fraud", "default", "is_default", "risk_flag"]:
        if name in col_map:
            risk_label_col = col_map[name]
            break

    if risk_label_col:
        df["fintech_risk_label"] = df[risk_label_col]
    else:
        df["fintech_risk_label"] = np.nan

    df["source_dataset"] = "D6_fintech_context"

    out_path = PROCESSED_DIR / "processed_D6_fintech.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] D6 processed and saved to {out_path}")


# --------------------------------------------------
#  Main driver
# --------------------------------------------------

def main():
    print(f"[INFO] RAW_DIR: {RAW_DIR}")
    print(f"[INFO] PROCESSED_DIR: {PROCESSED_DIR}")

    preprocess_D1()
    preprocess_D2()
    preprocess_D3()
    preprocess_D4()
    preprocess_D5()
    preprocess_D6()

    print("\n[DONE] All preprocessing steps completed.")
    print(f"Check processed files in: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
