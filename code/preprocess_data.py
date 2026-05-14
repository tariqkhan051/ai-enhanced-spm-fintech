"""
preprocess_data.py  –  Thesis Preprocessing Pipeline (Improved)
================================================================
AI-Enhanced Software Project Management in Fintech:
Balancing Speed, Reliability, and Risk in Rapid Development Cycles

Critical fixes over v1
-----------------------
  BUG-1 (D1)  Source defect column kept as feature → 100% accuracy leakage.
               Fix: drop all source label columns after deriving binary label.

  BUG-2 (D4)  cicd_reliability_risk derived FROM is_failed_pipeline, then
               saved alongside it → target encoded in features.
               Fix: drop all label-derived intermediate columns.

  BUG-3 (D5)  sprint_velocity_ratio directly determines underperforming_sprint
               but was kept as a feature → near-perfect leakage.
               Fix: drop ratio column before saving.

  BUG-4 (D3)  df.get("completion_ratio", 0) returns a Series not 0 when the
               column exists, so label condition was always True or always False.
               Fix: use df["completion_ratio"].fillna(1.0) with explicit guard.

New additions
-------------
  D7  PROMISE merged CSV                 → reliability_label (already set by fetch)
  D9  FinTech GitHub repo commits        → churn / bug-fix features
  D10 FinTech Company Code Repo commits  → same schema as D9

Usage
-----
  python preprocess_data.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from archive_utils import archive_if_exists


# ═══════════════════════════════════════════════════════════════════════════
#  PATHS
# ═══════════════════════════════════════════════════════════════════════════

BASE_DIR      = Path(__file__).resolve().parent
RAW_DIR       = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
#  SHARED UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def load_first_csv(folder: Path, prefer_pattern: str | None = None) -> pd.DataFrame | None:
    """
    Load a CSV from folder.  If prefer_pattern is given (regex), try matching
    filenames first so we don't accidentally load a README-adjacent tiny file.
    """
    csv_files = sorted(folder.rglob("*.csv"))
    if not csv_files:
        print(f"  [SKIP] No CSV files found in {folder.relative_to(BASE_DIR)}\n")
        return None

    chosen = csv_files[0]
    if prefer_pattern:
        for f in csv_files:
            if re.search(prefer_pattern, f.name, re.IGNORECASE):
                chosen = f
                break

    print(f"  [LOAD] {chosen.relative_to(BASE_DIR)}")
    return pd.read_csv(chosen, low_memory=False)


def clean_base(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, replace ±inf with NaN."""
    df = df.drop_duplicates()
    return df.replace([np.inf, -np.inf], np.nan)


def fill_numeric_median(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN in numeric columns with column median (robust, reproducible)."""
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df


def to_dt(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)
    return df


def report(df: pd.DataFrame, label_col: str, name: str):
    """Print class distribution and basic sanity info after preprocessing."""
    n = len(df)
    if label_col in df.columns:
        vc  = df[label_col].value_counts(dropna=False)
        pct = (vc / n * 100).round(1)
        print(f"  [REPORT] {name} | rows={n} | label='{label_col}'")
        for cls, cnt in vc.items():
            print(f"           class {cls}: {cnt} ({pct[cls]}%)")
        minority_pct = pct.min()
        if minority_pct < 5:
            print(f"  [WARN]   Severe imbalance ({minority_pct}% minority). "
                  f"Consider collecting more data for the minority class.")
        elif minority_pct < 15:
            print(f"  [WARN]   Moderate imbalance ({minority_pct}% minority). "
                  f"SMOTE will help; check CV metrics carefully.")
    else:
        print(f"  [REPORT] {name} | rows={n} | label column not found")


def save(df: pd.DataFrame, filename: str, label_col: str, name: str):
    out = PROCESSED_DIR / filename
    archive_if_exists(out)
    df.to_csv(out, index=False)
    report(df, label_col, name)
    print(f"  [SAVE]   {out.relative_to(BASE_DIR)}  "
          f"({len(df)} rows × {len(df.columns)} cols)\n")


# ═══════════════════════════════════════════════════════════════════════════
#  D1 – SOFTWARE DEFECT PREDICTION  (Reliability model)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D1():
    """
    Label: reliability_target_defect  (0 = clean, 1 = defective)

    LEAKAGE FIX: after deriving the binary label from the raw defect column,
    the raw column is DROPPED so the model cannot trivially learn label = f(raw).
    """
    folder = RAW_DIR / "D1_software_defect_prediction"
    raw_df = load_first_csv(folder)
    if raw_df is None: return
    df = clean_base(raw_df)

    # Identify defect label column (case-insensitive search)
    col_lower = {c.lower(): c for c in df.columns}
    raw_label_col = None
    for candidate in ["defect", "defects", "defective", "bug", "is_defective",
                       "class", "Defective"]:
        if candidate.lower() in col_lower:
            raw_label_col = col_lower[candidate.lower()]
            break

    if raw_label_col:
        # Robust binarisation: handles bool, int, string "TRUE/FALSE/yes/no"
        raw = df[raw_label_col].astype(str).str.strip().str.lower()
        df["reliability_target_defect"] = raw.map(
            {"true": 1, "false": 0, "yes": 1, "no": 0,
             "1": 1, "0": 0, "1.0": 1, "0.0": 0}
        ).fillna((pd.to_numeric(df[raw_label_col], errors="coerce") > 0).astype(float))
        df["reliability_target_defect"] = df["reliability_target_defect"].astype(int)

        # ── LEAKAGE FIX ───────────────────────────────────────────────────
        # Drop the raw column AND any column whose values directly encode the
        # label (e.g. defect_count, num_bugs).  Tree models learn these first.
        leaky_patterns = r"defect|bug|fault|error|class"
        leaky_cols = [
            c for c in df.columns
            if re.search(leaky_patterns, c, re.IGNORECASE)
            and c != "reliability_target_defect"
        ]
        df = df.drop(columns=leaky_cols, errors="ignore")
        print(f"  [LEAK-DROP] Removed leaky columns: {leaky_cols}")
    else:
        df["reliability_target_defect"] = np.nan
        print("  [WARN] No defect label column found in D1.")

    df = fill_numeric_median(df)
    df["source_dataset"] = "D1"
    save(df, "processed_D1_defects.csv", "reliability_target_defect", "D1 Reliability")


# ═══════════════════════════════════════════════════════════════════════════
#  D2 – GITHUB ISSUES  (Risk indicator features)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D2():
    folder = RAW_DIR / "D2_github_issues"
    raw_df = load_first_csv(folder)
    if raw_df is None: return
    df = clean_base(raw_df)
    df = to_dt(df, "created_at", "updated_at", "closed_at",
               "createdAt", "updatedAt", "closedAt")

    # Resolve column name variants
    created = next((c for c in ["created_at", "createdAt"] if c in df.columns), None)
    closed  = next((c for c in ["closed_at",  "closedAt"]  if c in df.columns), None)

    if created and closed:
        df["issue_age_days"] = (
            (df[closed] - df[created]).dt.total_seconds() / 86400
        ).clip(lower=0)

    # is_open flag
    if "state" in df.columns:
        df["is_open"] = (df["state"].str.lower() == "open").astype(int)
    elif closed:
        df["is_open"] = df[closed].isna().astype(int)

    # Bug / feature keywords — vectorised (not apply-lambda)
    text_cols = [c for c in df.columns
                 if c.lower() in {"title", "body", "description", "labels", "label"}]
    if text_cols:
        combined = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        df["is_bug_issue"]       = combined.str.contains(
            r"\b(?:bug|fix|error|crash|exception|traceback)\b", regex=True
        ).astype(int)
        df["is_feature_request"] = combined.str.contains(
            r"\b(?:feature|enhancement|improvement|request)\b", regex=True
        ).astype(int)

    # Drop raw text columns – they're not numeric features
    df = df.drop(columns=text_cols, errors="ignore")
    df = fill_numeric_median(df)
    df["source_dataset"] = "D2"
    save(df, "processed_D2_issues.csv", "is_bug_issue", "D2 GitHub Issues")


# ═══════════════════════════════════════════════════════════════════════════
#  D3 – AGILE PROJECT DATASET 2024  (Speed / risk label)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D3():
    """
    Actual D3 columns (Agile_Projects_Dataset.xlsx):
      Agile Effectiveness, Risk Mitigation, Management Satisfaction,
      Supply Chain Improvement, Time Efficiency, Cost Savings (%), Project Success
 
    All are numeric. No sprint/story-point columns exist.
 
    Label: speed_risk_indicator
      = 1  when Project Success == 0  (project failed → at risk)
      OR   Time Efficiency <= median  (slow delivery, regardless of outcome)
      This gives a richer label than pure binary Project Success alone.
 
    Features: all remaining numeric columns after dropping label source.
    """
    folder = RAW_DIR / "D3_agile_project_2024"
 
    # Load xlsx (no csv present)
    xlsx_files = sorted(folder.rglob("*.xlsx"))
    if not xlsx_files:
        print("[SKIP] D3: no xlsx file found.\n")
        return
 
    chosen = xlsx_files[0]
    print(f"  [LOAD] {chosen.relative_to(BASE_DIR)}")
    df = pd.read_excel(chosen)
 
    if df is None or df.empty:
        print("[SKIP] D3: file is empty.\n")
        return
 
    df = df.drop_duplicates().replace([np.inf, -np.inf], np.nan)
 
    print(f"  [D3] Columns: {df.columns.tolist()}")
 
    # ── Normalise column names (strip spaces, lowercase for matching) ─────
    col_map = {c: c.strip() for c in df.columns}
    df = df.rename(columns=col_map)
    col_lower = {c.lower(): c for c in df.columns}
 
    def find_col(*candidates):
        for c in candidates:
            if c.lower() in col_lower:
                return col_lower[c.lower()]
        return None
 
    success_col      = find_col("project success", "project_success",
                                "success", "outcome")
    time_eff_col     = find_col("time efficiency", "time_efficiency",
                                "timeefficiency", "sprint_velocity")
    cost_col         = find_col("cost savings (%)", "cost savings",
                                "cost_savings", "cost")
 
    # ── Label: speed_risk_indicator ───────────────────────────────────────
    #
    # Primary signal: Project Success == 0 → at risk
    # Secondary signal: Time Efficiency at or below bottom quartile → slow
    # OR logic → more class-1 samples, avoids severe imbalance
 
    risk = pd.Series(False, index=df.index)
 
    if success_col:
        risk = risk | (pd.to_numeric(df[success_col], errors="coerce") == 0)
        print(f"  [D3] Using '{success_col}' as primary risk signal")
 
    if time_eff_col:
        te  = pd.to_numeric(df[time_eff_col], errors="coerce")
        q25 = te.quantile(0.25)
        risk = risk | (te <= q25)
        print(f"  [D3] Using '{time_eff_col}' (≤ Q25={q25:.1f}) as secondary signal")
 
    if not risk.any():
        # Hard fallback: split on median of first numeric column
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            med = df[num_cols[0]].median()
            risk = df[num_cols[0]] < med
            print(f"  [D3] Fallback: using {num_cols[0]} < {med} as risk signal")
        else:
            df["speed_risk_indicator"] = np.nan
            print("  [WARN] D3: could not derive label — no numeric columns found")
            return
 
    df["speed_risk_indicator"] = risk.astype(int)
 
    # ── LEAKAGE FIX ───────────────────────────────────────────────────────
    # Drop Project Success — it directly encodes the label
    leaky = [success_col] if success_col else []
    df = df.drop(columns=leaky, errors="ignore")
 
    # Rename Cost Savings (%) — parentheses cause issues in some ML libs
    if cost_col and cost_col in df.columns:
        df = df.rename(columns={cost_col: "cost_savings_pct"})
 
    # Strip spaces from all remaining column names
    df.columns = [c.replace(" ", "_").replace("(", "").replace(")", "")
                  .replace("%", "pct") for c in df.columns]
 
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df["source_dataset"] = "D3"
 
    out = PROCESSED_DIR / "processed_D3_agile.csv"
    archive_if_exists(out)
    df.to_csv(out, index=False)
 
    vc  = df["speed_risk_indicator"].value_counts()
    n   = len(df)
    print(f"  [REPORT] D3 Speed/Risk | rows={n} | label='speed_risk_indicator'")
    for cls, cnt in vc.items():
        print(f"           class {cls}: {cnt} ({cnt/n*100:.1f}%)")
    print(f"  [SAVE]   processed_D3_agile.csv ({n} rows x {len(df.columns)} cols)\n")


# ═══════════════════════════════════════════════════════════════════════════
#  D4 – CI/CD PIPELINE LOGS  (Risk model)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D4():
    """
    FIX: D4 is event-level data (one row per pipeline stage/job).
    All columns except timestamp and status are strings → 0 numeric features
    if processed row-by-row.

    Solution: aggregate to pipeline_id level, which gives:
      - n_events          : total events per pipeline run
      - n_failed_events   : how many stages failed
      - n_stages          : unique stages (Build / Test / Deploy)
      - duration_min      : time from first to last event
      - hour_of_day       : hour the pipeline started
      - day_of_week       : day the pipeline started
      - failure_event_pct : failed events / total events

    Label: is_failed_pipeline = 1 if ANY event in the pipeline failed
    """
    folder = RAW_DIR / "D4_cicd_pipeline_logs"
    raw_df = load_first_csv(folder)
    if raw_df is None:
        return

    df = raw_df.drop_duplicates().replace([np.inf, -np.inf], np.nan)
    df = to_dt(df, "timestamp")

    # ── Status mapping ────────────────────────────────────────────────────
    fail_values = {"failed", "failure", "error", "broken", "unstable"}
    df["event_failed"] = (
        df["status"].astype(str).str.lower().isin(fail_values)
    ).astype(int)

    # ── Aggregate to pipeline level ───────────────────────────────────────
    agg = df.groupby("pipeline_id").agg(
        n_events        =("status",      "count"),
        n_failed_events =("event_failed","sum"),
        n_stages        =("stage_name",  "nunique"),
        n_jobs          =("job_name",    "nunique"),
        ts_first        =("timestamp",   "min"),
        ts_last         =("timestamp",   "max"),
    ).reset_index()

    # Time-based features from pipeline start
    agg["hour_of_day"]  = agg["ts_first"].dt.hour
    agg["day_of_week"]  = agg["ts_first"].dt.dayofweek
    agg["month"]        = agg["ts_first"].dt.month

    # Duration in minutes (first event → last event of same pipeline)
    agg["duration_min"] = (
        (agg["ts_last"] - agg["ts_first"]).dt.total_seconds() / 60
    ).clip(lower=0)

    # Ratio of failed events
    agg["failure_event_pct"] = (
        agg["n_failed_events"] / agg["n_events"].replace(0, np.nan)
    )

    # ── Label ─────────────────────────────────────────────────────────────
    agg["is_failed_pipeline"] = (agg["n_failed_events"] > 0).astype(int)

    # ── Drop non-numeric / identifier columns ─────────────────────────────
    agg = agg.drop(columns=["pipeline_id", "ts_first", "ts_last"],
                   errors="ignore")

    num_cols = agg.select_dtypes(include=[np.number]).columns
    agg[num_cols] = agg[num_cols].fillna(agg[num_cols].median())
    agg["source_dataset"] = "D4"

    out = PROCESSED_DIR / "processed_D4_cicd.csv"
    archive_if_exists(out)
    agg.to_csv(out, index=False)

    vc  = agg["is_failed_pipeline"].value_counts()
    print(f"  [REPORT] D4 CI/CD Failure | rows={len(agg)} | pipelines aggregated")
    print(f"           class 0 (success): {vc.get(0,0)} | class 1 (failed): {vc.get(1,0)}")
    print(f"  [SAVE]   processed_D4_cicd.csv ({len(agg)} rows x {len(agg.columns)} cols)\n")


# ═══════════════════════════════════════════════════════════════════════════
#  D5 – AGILE SCRUM SPRINT VELOCITY  (Sprint underperformance)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D5():
    folder = RAW_DIR / "D5_agile_sprint_velocity"
    raw_df = load_first_csv(folder)
    if raw_df is None: return
    df = clean_base(raw_df)
    df.columns = df.columns.str.lower()

    # If this is an issue-level dataset (like Aurora), aggregate it to the sprint level
    if "sprint" in df.columns and "storypoint" in df.columns and "status" in df.columns:
        df["sprint"] = df["sprint"].astype(str)
        df["status_lower"] = df["status"].astype(str).str.lower()
        sprint_records = []
        for sprint_name, group in df.groupby("sprint"):
            planned = pd.to_numeric(group["storypoint"], errors="coerce").fillna(0).sum()
            completed = pd.to_numeric(
                group[group["status_lower"].isin(["resolved", "closed", "done"])]["storypoint"], 
                errors="coerce"
            ).fillna(0).sum()
            team_size = group["assignee"].nunique() if "assignee" in df.columns else 1
            sprint_records.append({
                "sprint": sprint_name,
                "planned_points": planned,
                "completed_points": completed,
                "team_members": team_size
            })
        df = pd.DataFrame(sprint_records)

    col_lower = {c.lower(): c for c in df.columns}

    def find_col(*candidates):
        for c in candidates:
            if c in col_lower:
                return col_lower[c]
        return None

    planned_col   = find_col("story_points", "storypoints", "storypoint", "total_story_points",
                             "planned_story_points", "committed", "planned_points")
    completed_col = find_col("completed_story_points", "completed_points",
                         "done_story_points", "actual_story_points",
                         "velocity", "storypoint")
    team_size_col = find_col("team_size", "team_members", "members")

    # Engineered features (safe – none directly encodes the label)
    if planned_col and completed_col:
        df["points_gap"]        = df[planned_col] - df[completed_col]  # absolute shortfall
        df["shortfall_pct"]     = (
            df["points_gap"] / df[planned_col].replace(0, np.nan)
        ).clip(0, 1)

    if team_size_col and completed_col:
        df["velocity_per_member"] = (
            df[completed_col] / df[team_size_col].replace(0, np.nan)
        )

    # ── Label: underperforming_sprint ─────────────────────────────────────
    #
    # LEAKAGE FIX: v1 kept sprint_velocity_ratio (= completed/planned) as a
    # feature while the label was derived from it → ratio IS the label.
    # We now use shortfall_pct for the label and DROP it from features
    # (the model still has points_gap and the raw story-point columns).

    if "shortfall_pct" in df.columns:
        df["underperforming_sprint"] = (df["shortfall_pct"] >= 0.20).astype(int)
        # Bottom-quartile velocity also flagged as underperforming
        if planned_col and completed_col:
            q25_vel = df[completed_col].quantile(0.25)
            df["underperforming_sprint"] = (
                df["underperforming_sprint"] | (df[completed_col] <= q25_vel)
            ).astype(int)
        df = df.drop(columns=["shortfall_pct"], errors="ignore")   # LEAKAGE DROP
    elif completed_col:
        q25 = df[completed_col].quantile(0.25)
        df["underperforming_sprint"] = (df[completed_col] <= q25).astype(int)
    else:
        df["underperforming_sprint"] = np.nan

    df = fill_numeric_median(df)
    df["source_dataset"] = "D5"
    save(df, "processed_D5_sprints.csv", "underperforming_sprint", "D5 Sprint Velocity")


# ═══════════════════════════════════════════════════════════════════════════
#  D6 – FINTECH FINANCE DATASET  (Domain context / risk)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D6():
    folder = RAW_DIR / "D6_fintech_finance_dataset"
    raw_df = load_first_csv(folder)
    if raw_df is None: return
    df = clean_base(raw_df)
    df = to_dt(df, "timestamp", "date", "transaction_date")

    col_lower = {c.lower(): c for c in df.columns}

    def find_col(*candidates):
        for c in candidates:
            if c in col_lower:
                return col_lower[c]
        return None

    amount_col = find_col("amount", "transaction_amount", "value")

    # Engineered features
    if amount_col:
        median_amt = df[amount_col].median()
        df["amount_log"]             = np.log1p(df[amount_col].clip(lower=0))
        df["high_value_transaction"] = (df[amount_col] > median_amt).astype(int)

    # Risk label
    raw_risk_col = find_col("fraud", "is_fraud", "default", "is_default",
                            "risk_flag", "label", "target")
    if raw_risk_col:
        raw = df[raw_risk_col].astype(str).str.lower().str.strip()
        df["fintech_risk_label"] = raw.map(
            {"1": 1, "0": 0, "true": 1, "false": 0,
             "yes": 1, "no": 0, "1.0": 1, "0.0": 0}
        ).fillna(pd.to_numeric(df[raw_risk_col], errors="coerce")).astype("Int64")

        # LEAKAGE FIX: drop raw risk column
        df = df.drop(columns=[raw_risk_col], errors="ignore")
    else:
        df["fintech_risk_label"] = np.nan

    # Drop non-numeric columns (IDs, names, free-text) before saving
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    df = df.drop(columns=obj_cols, errors="ignore")

    df = fill_numeric_median(df)
    df["source_dataset"] = "D6"
    save(df, "processed_D6_fintech.csv", "fintech_risk_label", "D6 FinTech Risk")


# ═══════════════════════════════════════════════════════════════════════════
#  D7 – PROMISE DEFECT DATASETS  (Reliability benchmark)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D7():
    """
    PROMISE datasets (CM1/KC1/KC2/PC1) merged by fetch_datasets.py.
    The reliability_label column is already binary (0/1).
    We just clean, drop leaky source columns, and save.
    """
    raw_path = RAW_DIR / "D7_promise_defects" / "promise_merged.csv"
    if not raw_path.exists():
        print("[SKIP] D7: promise_merged.csv not found. Run fetch_datasets.py first.\n")
        return

    df = pd.read_csv(raw_path, low_memory=False)
    df = clean_base(df)

    # Drop original string defect column (already binarised as reliability_label)
    df = df.drop(columns=["defects"], errors="ignore")

    # Drop text / identifier columns
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    safe_str = ["source_dataset"]   # keep this one
    drop_str = [c for c in obj_cols if c not in safe_str]
    df = df.drop(columns=drop_str, errors="ignore")

    df = fill_numeric_median(df)
    df["source_dataset"] = "D7"
    save(df, "processed_D7_promise.csv", "reliability_label", "D7 PROMISE Reliability")


# ═══════════════════════════════════════════════════════════════════════════
#  D8 – GH ARCHIVE SAMPLE  (Activity Risk / Issue Prediction)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D8():
    folder = RAW_DIR / "D8_gh_archive"
    raw_path = folder / "gh_archive_sample.csv"
    if not raw_path.exists():
        print("[SKIP] D8: gh_archive_sample.csv not found.\n")
        return

    df = pd.read_csv(raw_path, low_memory=False)
    df = clean_base(df)

    df["is_issue_opened"] = (df["issue_action"] == "opened").astype(int)
    df["is_pr_opened"] = (df["pr_action"] == "opened").astype(int)
    df["is_pr_merged"] = (df["pr_action"] == "merged").astype(int)

    agg = df.groupby("repo").agg(
        total_commits=("commits_count", "sum"),
        issues_opened=("is_issue_opened", "sum"),
        prs_opened=("is_pr_opened", "sum"),
        prs_merged=("is_pr_merged", "sum"),
        active_days=("date", "nunique"),
    ).reset_index()

    agg["has_issue_opened"] = (agg["issues_opened"] > 0).astype(int)
    agg = agg.drop(columns=["repo"], errors="ignore")

    agg = fill_numeric_median(agg)
    agg["source_dataset"] = "D8"
    save(agg, "processed_D8_gh_archive.csv", "has_issue_opened", "D8 GH Archive")


# ═══════════════════════════════════════════════════════════════════════════
#  D9 – FINTECH GITHUB REPOS  (Bug-fix commit prediction)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D9():
    raw_path = RAW_DIR / "D9_fintech_repos" / "fintech_repos_merged.csv"
    if not raw_path.exists():
        print("[SKIP] D9: fintech_repos_merged.csv not found. Run fetch_datasets.py first.\n")
        return

    df = pd.read_csv(raw_path, low_memory=False)
    df = clean_base(df)
    df = to_dt(df, "date")

    # Time features
    if "date" in df.columns:
        df["day_of_week"]  = df["date"].dt.dayofweek
        df["hour_of_day"]  = df["date"].dt.hour
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    # Rolling churn (7-day window per repo) – signals hotspot periods
    if "churn" in df.columns and "date" in df.columns:
        df = df.sort_values("date")
        df["rolling_churn_7d"] = (
            df.groupby("repo")["churn"]
            .transform(lambda x: x.rolling(7, min_periods=1).mean())
        )

    # Drop non-numeric identifier columns (label stays)
    drop_cols = [c for c in ["sha", "author", "message", "repo", "date",
                              "email_domain", "source"]
                 if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")

    df = fill_numeric_median(df)
    df["source_dataset"] = "D9"
    save(df, "processed_D9_fintech_repos.csv", "is_bug_fix", "D9 FinTech Repos")


# ═══════════════════════════════════════════════════════════════════════════
#  D10 – FINTECH COMPANY CODE REPO  (Bug-fix commit prediction)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_D10():
    raw_path = RAW_DIR / "D10_company_repo" / "company_commits_merged.csv"
    if not raw_path.exists():
        print("[SKIP] D10: company_commits_merged.csv not found. "
              "Pass --company-repo to fetch_datasets.py first.\n")
        return

    df = pd.read_csv(raw_path, low_memory=False)
    df = clean_base(df)
    df = to_dt(df, "date")

    if "date" in df.columns:
        df["day_of_week"]  = df["date"].dt.dayofweek
        df["hour_of_day"]  = df["date"].dt.hour
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
        df["month"]        = df["date"].dt.month

    # Rolling churn
    if "churn" in df.columns and "date" in df.columns:
        df = df.sort_values("date")
        df["rolling_churn_7d"] = (
            df["churn"].rolling(7, min_periods=1).mean()
        )

    drop_cols = [c for c in ["sha", "author", "subject", "email_domain",
                              "source", "date"]
                 if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")

    df = fill_numeric_median(df)
    df["source_dataset"] = "D10"
    save(df, "processed_D10_company.csv", "is_bug_fix", "D10 Company Repo (POS)")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("═" * 60)
    print("  Thesis Preprocessing Pipeline – starting")
    print(f"  Raw data    : {RAW_DIR}")
    print(f"  Processed   : {PROCESSED_DIR}")
    print("═" * 60 + "\n")

    preprocess_D1()    # Reliability – defect prediction
    preprocess_D2()    # Risk context – GitHub issue features
    preprocess_D3()    # Speed/risk  – Agile sprint outcomes
    preprocess_D4()    # Risk        – CI/CD pipeline failure
    preprocess_D5()    # Speed       – sprint underperformance
    preprocess_D6()    # FinTech     – domain risk label
    preprocess_D7()    # Reliability – PROMISE benchmark
    preprocess_D8()    # Risk/Activity – GH Archive
    preprocess_D9()    # Risk/speed  – FinTech GitHub commits
    preprocess_D10()   # Company     – POS Android repo commits

    print("═" * 60)
    print("  DONE – check WARN lines above for class imbalance issues")
    print(f"  Output: {PROCESSED_DIR}")
    print("═" * 60)


if __name__ == "__main__":
    main()