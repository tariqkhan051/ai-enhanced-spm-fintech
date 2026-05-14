"""
ml_modeling.py  –  Thesis ML Pipeline (Improved)
==================================================
AI-Enhanced Software Project Management in Fintech:
Balancing Speed, Reliability, and Risk in Rapid Development Cycles

Improvements over v1
---------------------
  1. Leakage detection  – flags features with near-perfect label correlation
  2. Class-guard        – skips / warns when minority class < MIN_CLASS_SAMPLES
  3. SMOTE              – applied inside each CV fold (no leakage from resampling)
  4. 5-fold stratified CV for EVERY model on EVERY dataset
  5. Three models compared: RandomForest, DecisionTree, GradientBoosting
  6. Metrics: accuracy, balanced_accuracy, MCC, macro-F1, AUC-ROC (mean ± std)
  7. Plots: confusion matrix, per-model ROC overlay, feature importance, model bar chart
  8. metrics_summary.csv exported for copy-paste into thesis tables
  9. Wrappers for D7 (PROMISE), D9 (FinTech repos), D10 (company repo)

Usage
-----
  pip install scikit-learn imbalanced-learn pandas matplotlib numpy
  python ml_modeling.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from archive_utils import archive_if_exists

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    warnings.warn(
        "imbalanced-learn not installed → SMOTE disabled.\n"
        "Run: pip install imbalanced-learn",
        stacklevel=2,
    )

warnings.filterwarnings("ignore", category=FutureWarning)


# ═══════════════════════════════════════════════════════════════════════════
#  PATHS & CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

BASE_DIR      = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR   = BASE_DIR / "data" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS          = 5        # k-fold CV
RANDOM_STATE      = 42
MIN_CLASS_SAMPLES = 10       # skip dataset if minority class < this
LEAKAGE_THRESHOLD = 0.95     # flag features correlated > this with label
TOP_N_FEATURES    = 15       # feature importance bar chart

# Colour palette (thesis figures – colourblind-friendly)
PALETTE = {
    "RandomForest":     "#1b6ca8",
    "DecisionTree":     "#e07b39",
    "GradientBoosting": "#2ca02c",
    "neutral":          "#888888",
}


# ═══════════════════════════════════════════════════════════════════════════
#  THREE MODELS
# ═══════════════════════════════════════════════════════════════════════════

def build_models() -> dict:
    """Return fresh model instances (called per dataset to avoid state bleed)."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  LEAKAGE DETECTION
# ═══════════════════════════════════════════════════════════════════════════

def check_leakage(X: pd.DataFrame, y: pd.Series, dataset_name: str) -> list[str]:
    """
    Flag numeric features with point-biserial or Pearson correlation > threshold.
    Returns list of suspicious column names (printed as warning + excluded).
    """
    suspicious = []
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for col in X.columns:
            try:
                corr = abs(X[col].corr(y.astype(float)))
                if corr >= LEAKAGE_THRESHOLD:
                    suspicious.append(col)
                    print(f"  [LEAKAGE] {dataset_name}: '{col}' corr={corr:.4f} "
                          f"≥ {LEAKAGE_THRESHOLD} → EXCLUDED")
            except Exception:
                pass
    if not suspicious:
        print(f"  [OK] {dataset_name}: no leakage-suspect features found.")
    return suspicious


# ═══════════════════════════════════════════════════════════════════════════
#  SMOTE (applied inside CV to avoid leakage from resampling)
# ═══════════════════════════════════════════════════════════════════════════

def safe_smote(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE only when possible:
      - imbalanced-learn is installed
      - minority class has ≥ 6 samples (SMOTE k=5 default requires 6)
    Falls back to raw arrays silently.
    """
    if not SMOTE_AVAILABLE:
        return X_train, y_train

    counts = np.bincount(y_train.astype(int))
    if counts.min() < 6:
        return X_train, y_train   # too few minority samples for SMOTE

    try:
        sm = SMOTE(random_state=RANDOM_STATE)
        return sm.fit_resample(X_train, y_train)
    except Exception:
        return X_train, y_train


# ═══════════════════════════════════════════════════════════════════════════
#  CROSS-VALIDATED EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def cv_evaluate(
    model,
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    is_binary: bool,
) -> dict:
    """
    Run StratifiedKFold CV, return dict of mean ± std for each metric.
    SMOTE is applied inside the training fold only.
    """
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    fold_metrics: dict[str, list] = {
        "accuracy": [], "balanced_accuracy": [], "mcc": [],
        "f1_macro": [], "auc_roc": [],
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # SMOTE inside fold (only on training data)
        X_tr, y_tr = safe_smote(X_tr, y_tr)

        # GradientBoosting doesn't accept class_weight → use sample_weight
        fit_kwargs = {}
        if model_name == "GradientBoosting":
            fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y_tr)

        from sklearn.base import clone
        fold_model = clone(model)
        fold_model.fit(X_tr, y_tr, **fit_kwargs)

        y_pred = fold_model.predict(X_val)

        fold_metrics["accuracy"].append(accuracy_score(y_val, y_pred))
        fold_metrics["balanced_accuracy"].append(balanced_accuracy_score(y_val, y_pred))
        fold_metrics["mcc"].append(matthews_corrcoef(y_val, y_pred))
        fold_metrics["f1_macro"].append(f1_score(y_val, y_pred, average="macro", zero_division=0))

        # AUC-ROC (binary only)
        if is_binary and hasattr(fold_model, "predict_proba"):
            try:
                y_prob = fold_model.predict_proba(X_val)[:, 1]
                fold_metrics["auc_roc"].append(roc_auc_score(y_val, y_prob))
            except Exception:
                fold_metrics["auc_roc"].append(np.nan)
        else:
            fold_metrics["auc_roc"].append(np.nan)

    summary = {}
    for metric, vals in fold_metrics.items():
        arr = np.array(vals, dtype=float)
        valid = arr[~np.isnan(arr)]
        if len(valid):
            summary[f"{metric}_mean"] = float(np.mean(valid))
            summary[f"{metric}_std"]  = float(np.std(valid))
        else:
            summary[f"{metric}_mean"] = np.nan
            summary[f"{metric}_std"]  = np.nan

    return summary


# ═══════════════════════════════════════════════════════════════════════════
#  PLOTTING HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list,
    title: str,
    filename: str,
):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center", fontsize=11,
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    out = FIGURES_DIR / filename
    archive_if_exists(out)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    [PLOT] Confusion matrix → {out.name}")


def plot_roc_overlay(
    roc_data: dict,   # {model_name: (y_true, y_prob)}
    title: str,
    filename: str,
):
    """Plot all models' ROC curves on one axes for direct comparison."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y_true, y_prob) in roc_data.items():
        try:
            auc = roc_auc_score(y_true, y_prob)
            RocCurveDisplay.from_predictions(
                y_true, y_prob,
                name=f"{name} (AUC={auc:.3f})",
                ax=ax,
                color=PALETTE.get(name, "gray"),
            )
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random")
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9)
    plt.tight_layout()
    out = FIGURES_DIR / filename
    archive_if_exists(out)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    [PLOT] ROC overlay → {out.name}")


def plot_feature_importance(
    feature_names: list,
    importances: np.ndarray,
    title: str,
    filename: str,
):
    idx = np.argsort(importances)[::-1][:TOP_N_FEATURES]
    feats = [feature_names[i] for i in idx]
    vals  = importances[idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(range(len(feats)), vals[::-1],
                   color=PALETTE["neutral"], edgecolor="white")
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats[::-1], fontsize=9)
    ax.set_xlabel("Mean Decrease in Impurity", fontsize=10)
    ax.set_title(title, fontsize=12, pad=10)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    plt.tight_layout()
    out = FIGURES_DIR / filename
    archive_if_exists(out)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    [PLOT] Feature importance → {out.name}")


def plot_model_comparison(
    cv_results: dict,   # {model_name: {metric_mean: value, ...}}
    dataset_name: str,
    filename: str,
):
    """Grouped bar chart comparing all three models across key metrics."""
    metrics_shown = ["balanced_accuracy", "f1_macro", "auc_roc", "mcc"]
    metric_labels = ["Balanced\nAccuracy", "F1 (Macro)", "AUC-ROC", "MCC"]

    model_names = list(cv_results.keys())
    x = np.arange(len(metrics_shown))
    width = 0.22

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, mname in enumerate(model_names):
        vals  = [cv_results[mname].get(f"{m}_mean", np.nan) for m in metrics_shown]
        errs  = [cv_results[mname].get(f"{m}_std",  0.0)   for m in metrics_shown]
        offsets = (i - len(model_names) / 2 + 0.5) * width
        bars = ax.bar(
            x + offsets, vals, width,
            yerr=errs, capsize=4,
            label=mname,
            color=PALETTE.get(mname, "gray"),
            alpha=0.85,
            error_kw={"elinewidth": 1.2},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (mean ± std, 5-fold CV)", fontsize=10)
    ax.set_title(f"{dataset_name} – Model Comparison", fontsize=12, pad=10)
    ax.legend(fontsize=9)
    ax.axhline(0.5, color="red", linestyle="--", linewidth=0.8, alpha=0.5,
               label="Random baseline")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    out = FIGURES_DIR / filename
    archive_if_exists(out)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    [PLOT] Model comparison → {out.name}")


# ═══════════════════════════════════════════════════════════════════════════
#  CORE PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

ALL_RESULTS: list[dict] = []   # accumulate for final CSV export


def run_pipeline(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    drop_cols: list[str] | None = None,
):
    """
    Full ML pipeline for one dataset × one label:
      1. Validate data
      2. Leakage check
      3. 5-fold CV for RF + DT + GBM
      4. Final holdout evaluation (80/20 stratified split)
      5. Save all plots
      6. Append to ALL_RESULTS
    """
    print(f"\n{'─'*60}")
    print(f"  Dataset : {dataset_name}")
    print(f"  Label   : {label_col}")
    print(f"{'─'*60}")

    drop_cols = (drop_cols or []) + [label_col, "source_dataset", "source"]

    # ── 1. Validate ───────────────────────────────────────────────────────
    if label_col not in df.columns:
        print(f"  [SKIP] Column '{label_col}' not in dataframe.")
        return None, None

    df = df.dropna(subset=[label_col]).copy()
    if df.empty:
        print("  [SKIP] All label rows are NaN.")
        return None, None

    feature_cols = [
        c for c in df.columns
        if c not in set(drop_cols)
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        print("  [SKIP] No numeric feature columns.")
        return None, None

    X_raw = df[feature_cols].copy()
    y_raw = df[label_col].copy()

    # Fill NaN with column median (safe for tree models)
    X_raw = X_raw.fillna(X_raw.median(numeric_only=True))

    class_counts = y_raw.value_counts()
    print(f"  Samples : {len(df)}")
    print(f"  Classes : {dict(class_counts)}")

    if y_raw.nunique() < 2:
        print("  [SKIP] Only one class present – model cannot learn.")
        return None, None

    minority_n = int(class_counts.min())
    if minority_n < MIN_CLASS_SAMPLES:
        print(f"  [WARN] Minority class has only {minority_n} samples "
              f"(threshold={MIN_CLASS_SAMPLES}). Results will be unreliable. "
              f"Proceeding with caution.")

    is_binary = (y_raw.nunique() == 2)

    # ── 2. Leakage check ─────────────────────────────────────────────────
    suspect = check_leakage(X_raw, y_raw, dataset_name)
    safe_cols = [c for c in feature_cols if c not in suspect]
    if not safe_cols:
        print("  [SKIP] All features are leakage suspects. Check preprocessing.")
        return None, None

    X = X_raw[safe_cols].values
    y = y_raw.values

    # ── 3. 5-fold CV for all models ───────────────────────────────────────
    models = build_models()
    cv_results: dict[str, dict] = {}

    for model_name, model in models.items():
        print(f"\n  ── {model_name} (5-fold CV) ──")
        metrics = cv_evaluate(model, model_name, X, y, is_binary)
        cv_results[model_name] = metrics

        for k, v in sorted(metrics.items()):
            if "_mean" in k:
                metric   = k.replace("_mean", "")
                std_val  = metrics.get(f"{metric}_std", 0.0)
                print(f"    {metric:<22} {v:.4f} ± {std_val:.4f}")

        ALL_RESULTS.append({
            "dataset":          dataset_name,
            "label":            label_col,
            "model":            model_name,
            "n_samples":        len(df),
            "n_features":       len(safe_cols),
            "minority_class_n": minority_n,
            **{k: round(v, 4) for k, v in metrics.items()},
        })

    # ── 4. Final holdout evaluation (best CV model) ───────────────────────
    best_model_name = max(
        cv_results,
        key=lambda m: cv_results[m].get("balanced_accuracy_mean", 0),
    )
    print(f"\n  Best model (balanced accuracy): {best_model_name}")

    # Manual 80/20 stratified split for final confusion matrix + ROC
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # SMOTE on holdout training set
    X_train_sm, y_train_sm = safe_smote(X_train, y_train)

    roc_data: dict[str, tuple] = {}

    final_model = None

    for model_name, model in models.items():
        from sklearn.base import clone
        m = clone(model)
        fit_kwargs = {}
        if model_name == "GradientBoosting":
            fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y_train_sm)
        m.fit(X_train_sm, y_train_sm, **fit_kwargs)
        y_pred = m.predict(X_test)

        if model_name == best_model_name:
            final_model = m

        print(f"\n  [{model_name}] Holdout classification report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
        plot_confusion_matrix(
            cm, labels,
            title=f"{dataset_name} – {model_name}",
            filename=f"{dataset_name}_{model_name}_cm.png",
        )

        # Collect ROC data for overlay
        if is_binary and hasattr(m, "predict_proba"):
            try:
                y_prob = m.predict_proba(X_test)[:, 1]
                roc_data[model_name] = (y_test, y_prob)
            except Exception:
                pass

        # Feature importance (best model only)
        if model_name == best_model_name and hasattr(m, "feature_importances_"):
            plot_feature_importance(
                safe_cols,
                m.feature_importances_,
                title=f"{dataset_name} – Feature Importance ({model_name})",
                filename=f"{dataset_name}_feature_importance.png",
            )

    # ROC overlay for all models
    if roc_data:
        plot_roc_overlay(
            roc_data,
            title=f"{dataset_name} – ROC Curves",
            filename=f"{dataset_name}_roc_overlay.png",
        )

    # Model comparison bar chart
    plot_model_comparison(
        cv_results,
        dataset_name=dataset_name,
        filename=f"{dataset_name}_model_comparison.png",
    )

    return final_model, safe_cols


# ═══════════════════════════════════════════════════════════════════════════
#  DATASET WRAPPERS
# ═══════════════════════════════════════════════════════════════════════════

def run_D1():
    """D1 – Software Defect Prediction (Reliability model)."""
    path = PROCESSED_DIR / "processed_D1_defects.csv"
    if not path.exists():
        print("[SKIP] D1: processed file not found.")
        return None, None
    df = pd.read_csv(path)
    return run_pipeline(df, "reliability_target_defect", "D1_reliability")


def run_D2():
    """D2 – GitHub Issues (Bug Issue Prediction)."""
    path = PROCESSED_DIR / "processed_D2_issues.csv"
    if not path.exists():
        print("[SKIP] D2: processed file not found.")
        return
    df = pd.read_csv(path)
    run_pipeline(df, "is_bug_issue", "D2_github_issues")


def run_D3():
    """D3 – Agile Project 2024 (Speed / risk indicator)."""
    path = PROCESSED_DIR / "processed_D3_agile.csv"
    if not path.exists():
        print("[SKIP] D3: processed file not found.")
        return
    df = pd.read_csv(path)
    run_pipeline(df, "speed_risk_indicator", "D3_speed_risk")


def run_D4():
    """D4 – CI/CD Pipeline Logs (Pipeline failure prediction)."""
    path = PROCESSED_DIR / "processed_D4_cicd.csv"
    if not path.exists():
        print("[SKIP] D4: processed file not found.")
        return
    df = pd.read_csv(path)
    run_pipeline(df, "is_failed_pipeline", "D4_cicd_failure")


def run_D5():
    """D5 – Sprint Velocity (Underperforming sprint detection)."""
    path = PROCESSED_DIR / "processed_D5_sprints.csv"
    if not path.exists():
        print("[SKIP] D5: processed file not found.")
        return
    df = pd.read_csv(path)
    run_pipeline(df, "underperforming_sprint", "D5_sprint_perf")


def run_D6():
    """D6 – FinTech Finance Dataset (FinTech risk label)."""
    path = PROCESSED_DIR / "processed_D6_fintech.csv"
    if not path.exists():
        print("[SKIP] D6: processed file not found.")
        return
    df = pd.read_csv(path)
    if "fintech_risk_label" not in df.columns or df["fintech_risk_label"].nunique() < 2:
        print("[SKIP] D6: label missing or single-class.")
        return
    run_pipeline(df, "fintech_risk_label", "D6_fintech_risk")


def run_D7(d1_model, d1_features):
    """
    D7 – PROMISE Defect Datasets (merged CM1/KC1/KC2/PC1).
    Provides a credible benchmark for the Reliability model.
    Now validates the D1 trained model instead of training independently.
    """
    if d1_model is None or d1_features is None:
        print("[SKIP] D7: D1 model not provided.")
        return

    path = PROCESSED_DIR / "processed_D7_promise.csv"
    # Fall back to raw merged if no preprocessing done yet
    fallback = BASE_DIR / "data" / "raw" / "D7_promise_defects" / "promise_merged.csv"
    chosen = path if path.exists() else (fallback if fallback.exists() else None)

    if chosen is None:
        print("[SKIP] D7: no file found. Run fetch_datasets.py first.")
        return

    df = pd.read_csv(chosen)
    if "reliability_label" not in df.columns:
        print("[SKIP] D7: 'reliability_label' column missing.")
        return

    print(f"\n{'─'*60}")
    print(f"  Dataset : D7_promise_reliability (Validation)")
    print(f"  Label   : reliability_label")
    print(f"{'─'*60}")

    for col in d1_features:
        if col not in df.columns:
            df[col] = 0

    X_d7 = df[d1_features].copy()
    X_d7 = X_d7.fillna(X_d7.median(numeric_only=True)).fillna(0).values
    y_d7 = df["reliability_label"].values

    if len(np.unique(y_d7)) < 2:
        print("  [SKIP] D7: Only one class present in D7.")
        return

    y_pred = d1_model.predict(X_d7)

    print("\n  [D1-Model on D7] Classification report:")
    print(classification_report(y_d7, y_pred, zero_division=0))

    cm = confusion_matrix(y_d7, y_pred)
    labels = sorted(np.unique(np.concatenate([y_d7, y_pred])))
    plot_confusion_matrix(
        cm, labels,
        title=f"D7_promise_reliability – D1_Model_Validation",
        filename=f"D7_promise_reliability_validation_cm.png",
    )

    if hasattr(d1_model, "predict_proba"):
        try:
            y_prob = d1_model.predict_proba(X_d7)[:, 1]
            roc_data = {"D1_Model_on_D7": (y_d7, y_prob)}
            plot_roc_overlay(
                roc_data,
                title="D7_promise_reliability – ROC Curves",
                filename="D7_promise_reliability_validation_roc_overlay.png",
            )
        except Exception:
            pass


def run_D8():
    """D8 – GH Archive (Issue opening prediction based on activity)."""
    path = PROCESSED_DIR / "processed_D8_gh_archive.csv"
    if not path.exists():
        print("[SKIP] D8: processed file not found.")
        return
    df = pd.read_csv(path)
    if "has_issue_opened" not in df.columns or df["has_issue_opened"].nunique() < 2:
        print("[SKIP] D8: label missing or single class.")
        return
    run_pipeline(df, "has_issue_opened", "D8_gh_archive_activity")


def run_D9():
    """D9 – FinTech GitHub repos (commit churn + bug-fix prediction)."""
    path = PROCESSED_DIR / "processed_D9_fintech_repos.csv"
    fallback = (
        BASE_DIR / "data" / "raw" / "D9_fintech_repos" / "fintech_repos_merged.csv"
    )
    chosen = path if path.exists() else (fallback if fallback.exists() else None)

    if chosen is None:
        print("[SKIP] D9: no file found. Run fetch_datasets.py first.")
        return

    df = pd.read_csv(chosen)
    # is_bug_fix already computed by fetch_datasets.py
    if "is_bug_fix" not in df.columns:
        print("[SKIP] D9: 'is_bug_fix' column missing.")
        return

    # Parse date → numeric features
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        df["day_of_week"]  = df["date"].dt.dayofweek
        df["hour_of_day"]  = df["date"].dt.hour
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    run_pipeline(
        df,
        label_col="is_bug_fix",
        dataset_name="D9_fintech_bugfix",
        drop_cols=["sha", "date", "author", "message", "repo"],
    )


def run_D10():
    """D10 – Company POS Android repo (bug-fix commit prediction)."""
    path = PROCESSED_DIR / "processed_D10_company.csv"
    fallback = (
        BASE_DIR / "data" / "raw" / "D10_company_repo" / "company_commits.csv"
    )
    chosen = path if path.exists() else (fallback if fallback.exists() else None)

    if chosen is None:
        print("[SKIP] D10: no file. Pass --company-repo to fetch_datasets.py first.")
        return

    df = pd.read_csv(chosen)
    if "is_bug_fix" not in df.columns:
        print("[SKIP] D10: 'is_bug_fix' column missing.")
        return

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        df["day_of_week"]  = df["date"].dt.dayofweek
        df["hour_of_day"]  = df["date"].dt.hour
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    run_pipeline(
        df,
        label_col="is_bug_fix",
        dataset_name="D10_company_bugfix",
        drop_cols=["sha", "date", "author", "subject", "email_domain", "source"],
    )


# ═══════════════════════════════════════════════════════════════════════════
#  EXPORT: metrics_summary.csv
# ═══════════════════════════════════════════════════════════════════════════

def export_metrics():
    if not ALL_RESULTS:
        print("\n[WARN] No results to export.")
        return

    df_out = pd.DataFrame(ALL_RESULTS)

    # Reorder for readability
    front = [
        "dataset", "label", "model", "n_samples",
        "n_features", "minority_class_n",
        "accuracy_mean", "accuracy_std",
        "balanced_accuracy_mean", "balanced_accuracy_std",
        "mcc_mean", "mcc_std",
        "f1_macro_mean", "f1_macro_std",
        "auc_roc_mean", "auc_roc_std",
    ]
    other = [c for c in df_out.columns if c not in front]
    df_out = df_out[front + other]

    out_csv = FIGURES_DIR / "metrics_summary.csv"
    archive_if_exists(out_csv)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[EXPORT] metrics_summary.csv → {out_csv}")
    print(df_out[["dataset", "model",
                   "balanced_accuracy_mean", "mcc_mean",
                   "f1_macro_mean", "auc_roc_mean"]].to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("═" * 60)
    print("  Thesis ML Pipeline – starting")
    print(f"  Processed data : {PROCESSED_DIR}")
    print(f"  Figures output : {FIGURES_DIR}")
    print(f"  CV folds       : {N_SPLITS}")
    print(f"  SMOTE          : {'enabled' if SMOTE_AVAILABLE else 'DISABLED (install imbalanced-learn)'}")
    print("═" * 60)

    d1_model, d1_features = run_D1()    # Reliability – defect prediction
    run_D2()    # Reliability/Risk – GitHub Issues
    run_D3()    # Speed/risk – Agile project outcomes
    run_D4()    # Risk       – CI/CD pipeline failure
    run_D5()    # Speed      – underperforming sprint detection
    run_D6()    # FinTech    – domain risk label (if available)
    run_D7(d1_model, d1_features)    # Reliability benchmark – PROMISE NASA datasets
    run_D8()    # Risk/Activity – GH Archive
    run_D9()    # Risk/speed – FinTech repo bug-fix commits
    run_D10()   # Company    – POS Android repo bug-fix commits

    export_metrics()

    print("\n" + "═" * 60)
    print("  ALL DONE")
    print("═" * 60)


if __name__ == "__main__":
    main()