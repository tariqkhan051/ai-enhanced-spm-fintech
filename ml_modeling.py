"""
ML Modelling & Graphs Script
for Thesis:
AI-Enhanced Software Project Management in Fintech:
Balancing Speed, Reliability, and Risk in Rapid Development Cycles

This script:
    - Loads processed datasets from data/processed/
    - Trains RandomForest models on key targets:
        * D1: reliability_target_defect
        * D3: speed_risk_indicator
        * D4: is_failed_pipeline
        * D5: underperforming_sprint
        * D6: fintech_risk_label (if available)
    - Prints evaluation metrics
    - Saves:
        * Confusion matrix plots
        * ROC curves (for binary labels)
        * Feature importance plots

Run:
    python ml_modeling.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay,
)


# --------------------------------------------------
#  Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "data" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
#  Generic training & plotting utilities
# --------------------------------------------------

def train_and_evaluate(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    drop_cols=None,
    model=None,
):
    """
    Generic trainer for classification models on a processed dataset.
    - df: processed DataFrame
    - label_col: target column name
    - dataset_name: for logging and output naming
    - drop_cols: columns to ignore (IDs, text, etc.)
    - model: sklearn classifier (if None, default RandomForestClassifier)
    """

    print(f"\n===== Dataset: {dataset_name} | Label: {label_col} =====")

    if drop_cols is None:
        drop_cols = []

    if label_col not in df.columns:
        print(f"[WARN] Label column '{label_col}' not found in {dataset_name}. Skipping.")
        return

    # Drop rows where label is NaN
    df = df.dropna(subset=[label_col])
    if df.empty:
        print(f"[WARN] No labelled rows available for {dataset_name}. Skipping.")
        return

    # Basic drop of clearly non-feature columns
    to_drop = set(drop_cols + [label_col, "source_dataset"])
    feature_cols = [
        c for c in df.columns
        if c not in to_drop and pd.api.types.is_numeric_dtype(df[c])
    ]

    if not feature_cols:
        print(f"[WARN] No numeric feature columns found for {dataset_name}. Skipping.")
        return

    X = df[feature_cols]
    y = df[label_col]

    print(f"[INFO] Number of samples: {len(df)}")
    print(f"[INFO] Feature columns ({len(feature_cols)}): {feature_cols[:10]}{' ...' if len(feature_cols) > 10 else ''}")
    print(f"[INFO] Label distribution:\n{y.value_counts()}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Default model: RandomForestClassifier
    if model is None:
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    print("\n[RESULTS] Classification report:")
    print(classification_report(y_test, y_pred))

    acc = (y_pred == y_test).mean()
    print(f"[RESULTS] Accuracy: {acc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(
        cm,
        labels=sorted(y.unique()),
        title=f"{dataset_name} – Confusion Matrix",
        filename=f"{dataset_name}_confusion_matrix.png",
    )

    # ROC curve (only if binary)
    if y.nunique() == 2:
        try:
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
                auc = roc_auc_score(y_test, y_prob)
                print(f"[RESULTS] ROC AUC: {auc:.4f}")
                plot_roc_curve(
                    y_test,
                    y_prob,
                    title=f"{dataset_name} – ROC Curve (AUC={auc:.2f})",
                    filename=f"{dataset_name}_roc_curve.png",
                )
        except Exception as e:
            print(f"[WARN] Could not compute ROC AUC for {dataset_name}: {e}")

    # Feature importance
    if hasattr(model, "feature_importances_"):
        plot_feature_importance(
            feature_cols,
            model.feature_importances_,
            title=f"{dataset_name} – Feature Importance",
            filename=f"{dataset_name}_feature_importance.png",
        )

    print(f"[DONE] Completed modelling for {dataset_name}.")


def plot_confusion_matrix(cm, labels, title, filename):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title(title)

    # Print numbers in cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Confusion matrix saved to {out_path}")


def plot_roc_curve(y_true, y_prob, title, filename):
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[PLOT] ROC curve saved to {out_path}")


def plot_feature_importance(features, importances, title, filename, top_n=15):
    # Sort by importance
    idx = np.argsort(importances)[::-1][:top_n]
    top_features = [features[i] for i in idx]
    top_importances = importances[idx]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(range(len(top_features)), top_importances[::-1])
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(title)
    plt.tight_layout()

    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Feature importance saved to {out_path}")


# --------------------------------------------------
#  Dataset-specific wrappers
# --------------------------------------------------

def run_D1():
    path = PROCESSED_DIR / "processed_D1_defects.csv"
    if not path.exists():
        print("[WARN] D1 processed file not found, skipping D1.")
        return
    df = pd.read_csv(path)
    train_and_evaluate(
        df=df,
        label_col="reliability_target_defect",
        dataset_name="D1_reliability",
        drop_cols=[],
    )


def run_D3():
    path = PROCESSED_DIR / "processed_D3_agile.csv"
    if not path.exists():
        print("[WARN] D3 processed file not found, skipping D3.")
        return
    df = pd.read_csv(path)
    train_and_evaluate(
        df=df,
        label_col="speed_risk_indicator",
        dataset_name="D3_speed_risk",
        drop_cols=[],
    )


def run_D4():
    path = PROCESSED_DIR / "processed_D4_cicd.csv"
    if not path.exists():
        print("[WARN] D4 processed file not found, skipping D4.")
        return
    df = pd.read_csv(path)
    train_and_evaluate(
        df=df,
        label_col="is_failed_pipeline",
        dataset_name="D4_cicd_failure",
        drop_cols=[],
    )


def run_D5():
    path = PROCESSED_DIR / "processed_D5_sprints.csv"
    if not path.exists():
        print("[WARN] D5 processed file not found, skipping D5.")
        return
    df = pd.read_csv(path)
    train_and_evaluate(
        df=df,
        label_col="underperforming_sprint",
        dataset_name="D5_sprint_performance",
        drop_cols=[],
    )


def run_D6():
    path = PROCESSED_DIR / "processed_D6_fintech.csv"
    if not path.exists():
        print("[WARN] D6 processed file not found, skipping D6.")
        return
    df = pd.read_csv(path)
    if "fintech_risk_label" not in df.columns:
        print("[WARN] No 'fintech_risk_label' in D6. Skipping.")
        return
    # Only run if label has at least 2 classes
    if df["fintech_risk_label"].nunique() < 2:
        print("[WARN] fintech_risk_label has fewer than 2 classes. Skipping.")
        return

    train_and_evaluate(
        df=df,
        label_col="fintech_risk_label",
        dataset_name="D6_fintech_risk",
        drop_cols=[],
    )


# --------------------------------------------------
#  Main
# --------------------------------------------------

def main():
    print(f"[INFO] Using processed data from: {PROCESSED_DIR}")
    print(f"[INFO] Figures will be saved to: {FIGURES_DIR}")

    run_D1()
    run_D3()
    run_D4()
    run_D5()
    run_D6()

    print("\n[ALL DONE] Modelling completed for available datasets.")


if __name__ == "__main__":
    main()
