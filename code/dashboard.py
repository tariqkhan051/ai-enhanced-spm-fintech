"""
dashboard.py  –  AI-Enhanced FinTech Project Management Dashboard (Improved)
=============================================================================
Thesis: AI-Enhanced Software Project Management in Fintech:
        Balancing Speed, Reliability, and Risk in Rapid Development Cycles

Run:
    streamlit run dashboard.py

Fixes over v1
-------------
  FIX-1  Models cached with @st.cache_resource – no retraining on tab switch.
  FIX-2  All three models (RF / DT / GBM) trained and compared side-by-side.
  FIX-3  Metrics: balanced_accuracy, MCC, macro-F1, AUC  (not just accuracy).
  FIX-4  All datasets loaded: D1, D3, D4, D5, D6, D7, D9, D10.
  FIX-5  Removed reference to dropped column sprint_velocity_ratio.
  FIX-6  Column name aligned with preprocessor (pipeline_duration_min).
  FIX-7  Predictive Alert System with severity tiers (RED / AMBER / GREEN).
  FIX-8  Automated Recommendations engine based on feature importance.
  FIX-9  Model Comparison tab with grouped bar charts across all datasets.
  FIX-10 Sidebar: threshold controls, dataset info, download buttons.
"""

from __future__ import annotations

import time
_t0 = time.perf_counter()
def log_time(msg: str):
    elapsed = time.perf_counter() - _t0
    print(f"[{elapsed:6.2f}s] {msg}", flush=True)

log_time("Starting dashboard.py imports...")

import pathlib
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
log_time("Finished imports")

try:
    from imblearn.over_sampling import SMOTE
    _SMOTE = True
except ImportError:
    _SMOTE = False


# ═══════════════════════════════════════════════════════════════════════════
#  CONSTANTS & PATHS
# ═══════════════════════════════════════════════════════════════════════════

BASE_DIR      = pathlib.Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Alert thresholds (overridable in sidebar)
DEFAULT_THRESHOLDS = {
    "defect_rate":          0.30,   # > 30% modules defective → RED
    "failure_rate":         0.25,   # > 25% pipelines failing → RED
    "underperforming_rate": 0.35,   # > 35% sprints underperforming → RED
}

MODELS_CONFIG = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        random_state=42, n_jobs=-1,
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced", max_depth=10,
        min_samples_leaf=5, random_state=42,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05,
        max_depth=4, subsample=0.8, random_state=42,
    ),
}

PALETTE = {
    "Random Forest":    "#1b6ca8",
    "Decision Tree":    "#e07b39",
    "Gradient Boosting":"#2ca02c",
    "alert_red":        "#d62728",
    "alert_amber":      "#ff7f0e",
    "alert_green":      "#2ca02c",
}

N_CV_FOLDS = 5


# ═══════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> Optional[pd.DataFrame]:
    path = PROCESSED_DIR / filename
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return None


def load_all_datasets() -> dict[str, Optional[pd.DataFrame]]:
    return {
        "D1":  load_csv("processed_D1_defects.csv"),
        "D2":  load_csv("processed_D2_issues.csv"),
        "D3":  load_csv("processed_D3_agile.csv"),
        "D4":  load_csv("processed_D4_cicd.csv"),
        "D5":  load_csv("processed_D5_sprints.csv"),
        "D6":  load_csv("processed_D6_fintech.csv"),
        "D7":  load_csv("processed_D7_promise.csv"),
        "D8":  load_csv("processed_D8_gh_archive.csv"),
        "D9":  load_csv("processed_D9_fintech_repos.csv"),
        "D10": load_csv("processed_D10_company.csv"),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL TRAINING (cached – never retrains on tab switch)
# ═══════════════════════════════════════════════════════════════════════════

def _safe_smote(X, y):
    if not _SMOTE:
        return X, y
    counts = np.bincount(y.astype(int))
    if counts.min() < 6:
        return X, y
    try:
        return SMOTE(random_state=42).fit_resample(X, y)
    except Exception:
        return X, y


@st.cache_resource(show_spinner=False)
def train_all_models(
    dataset_key: str,
    label_col: str,
    _df_hash: int,          # used to bust cache when data changes
) -> Optional[dict]:
    """
    Train RF / DT / GBM with 5-fold CV + holdout split.
    Returns dict of per-model metrics + holdout predictions.
    Cached by (dataset_key, label_col, data_hash) so reruns are instant.
    """
    df = load_csv(f"processed_{dataset_key}_*.csv".replace("*", {
        "D1": "defects", "D2": "issues", "D3": "agile", "D4": "cicd",
        "D5": "sprints", "D6": "fintech", "D7": "promise",
        "D8": "gh_archive", "D9": "fintech_repos", "D10": "company",
    }.get(dataset_key, dataset_key)))

    if df is None or label_col not in df.columns:
        return None

    df = df.dropna(subset=[label_col]).copy()
    if df.empty or df[label_col].nunique() < 2:
        return None

    drop = {"source_dataset", "source", label_col}
    feat_cols = [
        c for c in df.columns
        if c not in drop and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feat_cols:
        return None

    X = df[feat_cols].fillna(df[feat_cols].median()).values
    y = df[label_col].values
    is_binary = (len(np.unique(y)) == 2)

    # ── Holdout split ──────────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_tr_sm, y_tr_sm = _safe_smote(X_tr, y_tr)

    results = {}
    skf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=42)

    for name, base_model in MODELS_CONFIG.items():
        # ── 5-fold CV ──────────────────────────────────────────────────────
        cv_scores = {"bal_acc": [], "mcc": [], "f1": [], "auc": []}
        for tr_idx, va_idx in skf.split(X, y):
            Xf_tr, Xf_va = X[tr_idx], X[va_idx]
            yf_tr, yf_va = y[tr_idx], y[va_idx]
            Xf_tr, yf_tr = _safe_smote(Xf_tr, yf_tr)

            m = clone(base_model)
            kw = {}
            if name == "Gradient Boosting":
                kw["sample_weight"] = compute_sample_weight("balanced", yf_tr)
            m.fit(Xf_tr, yf_tr, **kw)

            yp = m.predict(Xf_va)
            cv_scores["bal_acc"].append(balanced_accuracy_score(yf_va, yp))
            cv_scores["mcc"].append(matthews_corrcoef(yf_va, yp))
            cv_scores["f1"].append(f1_score(yf_va, yp, average="macro", zero_division=0))
            if is_binary and hasattr(m, "predict_proba"):
                try:
                    cv_scores["auc"].append(
                        roc_auc_score(yf_va, m.predict_proba(Xf_va)[:, 1])
                    )
                except Exception:
                    cv_scores["auc"].append(np.nan)

        # ── Final holdout ─────────────────────────────────────────────────
        final_m = clone(base_model)
        kw2 = {}
        if name == "Gradient Boosting":
            kw2["sample_weight"] = compute_sample_weight("balanced", y_tr_sm)
        final_m.fit(X_tr_sm, y_tr_sm, **kw2)

        y_pred = final_m.predict(X_te)
        y_prob = None
        auc_holdout = None
        if is_binary and hasattr(final_m, "predict_proba"):
            try:
                y_prob = final_m.predict_proba(X_te)[:, 1]
                auc_holdout = roc_auc_score(y_te, y_prob)
            except Exception:
                pass

        results[name] = {
            # CV metrics (mean ± std)
            "cv_bal_acc_mean": float(np.nanmean(cv_scores["bal_acc"])),
            "cv_bal_acc_std":  float(np.nanstd(cv_scores["bal_acc"])),
            "cv_mcc_mean":     float(np.nanmean(cv_scores["mcc"])),
            "cv_mcc_std":      float(np.nanstd(cv_scores["mcc"])),
            "cv_f1_mean":      float(np.nanmean(cv_scores["f1"])),
            "cv_f1_std":       float(np.nanstd(cv_scores["f1"])),
            "cv_auc_mean":     float(np.nanmean(cv_scores["auc"])) if cv_scores["auc"] else np.nan,
            # Holdout
            "holdout_accuracy":      accuracy_score(y_te, y_pred),
            "holdout_bal_accuracy":  balanced_accuracy_score(y_te, y_pred),
            "holdout_mcc":           matthews_corrcoef(y_te, y_pred),
            "holdout_f1":            f1_score(y_te, y_pred, average="macro", zero_division=0),
            "holdout_auc":           auc_holdout,
            "confusion_matrix":      confusion_matrix(y_te, y_pred),
            "y_test":                y_te,
            "y_pred":                y_pred,
            "y_prob":                y_prob,
            "feature_cols":          feat_cols,
            "importances":           getattr(final_m, "feature_importances_", None),
            "n_samples":             len(df),
            "class_counts":          dict(zip(*np.unique(y, return_counts=True))),
            "is_binary":             is_binary,
        }

    return results


class LazyModelResults:
    """Lazy evaluation of model results to speed up startup."""
    def __init__(self, datasets: dict):
        self.datasets = datasets
        self._cache = {}
        self.spec = {
            "D1":  ("D1",  "reliability_target_defect"),
            "D2":  ("D2",  "is_bug_issue"),
            "D3":  ("D3",  "speed_risk_indicator"),
            "D4":  ("D4",  "is_failed_pipeline"),
            "D5":  ("D5",  "underperforming_sprint"),
            "D6":  ("D6",  "fintech_risk_label"),
            "D7":  ("D7",  "reliability_label"),
            "D8":  ("D8",  "has_issue_opened"),
            "D9":  ("D9",  "is_bug_fix"),
            "D10": ("D10", "is_bug_fix"),
        }

    def get(self, key: str) -> Optional[dict]:
        if key not in self._cache:
            if key not in self.spec:
                self._cache[key] = None
            else:
                ds_key, label = self.spec[key]
                df = self.datasets.get(key)
                if df is None or label not in df.columns:
                    self._cache[key] = None
                else:
                    log_time(f"Training/Loading model for {key}...")
                    _hash = hash(str(df.shape) + str(df.columns.tolist()))
                    self._cache[key] = train_all_models(ds_key, label, _hash)
                    log_time(f"Finished model for {key}")
        return self._cache[key]


# ═══════════════════════════════════════════════════════════════════════════
#  KPIs & ALERT ENGINE
# ═══════════════════════════════════════════════════════════════════════════

def compute_kpis(datasets: dict) -> dict:
    kpis = {}

    def rate(df, col):
        if df is not None and col in df.columns:
            s = df[col].dropna()
            if not s.empty:
                return float(s.mean()), len(s)
        return None, 0

    kpis["defect_rate"],          kpis["d1_n"]  = rate(datasets["D1"],  "reliability_target_defect")
    kpis["issue_bug_rate"],       kpis["d2_n"]  = rate(datasets["D2"],  "is_bug_issue")
    kpis["failure_rate"],         kpis["d4_n"]  = rate(datasets["D4"],  "is_failed_pipeline")
    kpis["under_rate"],           kpis["d5_n"]  = rate(datasets["D5"],  "underperforming_sprint")
    kpis["speed_risk_rate"],      kpis["d3_n"]  = rate(datasets["D3"],  "speed_risk_indicator")
    kpis["fintech_risk_rate"],    kpis["d6_n"]  = rate(datasets["D6"],  "fintech_risk_label")
    kpis["promise_defect_rate"],  kpis["d7_n"]  = rate(datasets["D7"],  "reliability_label")
    kpis["issue_open_rate"],      kpis["d8_n"]  = rate(datasets["D8"],  "has_issue_opened")
    kpis["bugfix_rate"],          kpis["d9_n"]  = rate(datasets["D9"],  "is_bug_fix")
    kpis["company_bugfix_rate"],  kpis["d10_n"] = rate(datasets["D10"], "is_bug_fix")
    return kpis


def severity(value: Optional[float], threshold: float) -> str:
    if value is None:
        return "gray"
    if value >= threshold:
        return "red"
    if value >= threshold * 0.75:
        return "amber"
    return "green"


def generate_alerts(kpis: dict, thresholds: dict) -> list[dict]:
    checks = [
        ("defect_rate",     thresholds["defect_rate"],
         "Defect Rate",
         "Defect density is high. Increase code review coverage and unit test thresholds before next release."),
        ("failure_rate",    thresholds["failure_rate"],
         "CI/CD Failure Rate",
         "Pipeline failure rate is elevated. Review flaky tests, infra stability, and deployment gate checks."),
        ("under_rate",      thresholds["underperforming_rate"],
         "Sprint Underperformance",
         "Too many sprints are failing to complete planned work. Reduce sprint load or improve story-point estimation."),
        ("speed_risk_rate", thresholds["defect_rate"],
         "Agile Speed Risk",
         "Agile speed-risk indicator is elevated. Review backlog sizing and sprint commitment levels."),
    ]
    alerts = []
    for key, thresh, label, rec in checks:
        val = kpis.get(key)
        sev = severity(val, thresh)
        if sev != "gray":
            alerts.append({
                "label":       label,
                "value":       val,
                "severity":    sev,
                "threshold":   thresh,
                "recommendation": rec,
            })
    return sorted(alerts, key=lambda a: {"red": 0, "amber": 1}.get(a["severity"], 2))


def recommendation_from_importance(
    feature_cols: list[str],
    importances: np.ndarray,
    dataset_label: str,
) -> list[str]:
    """Generate plain-English recommendations from top feature importances."""
    top_idx  = np.argsort(importances)[::-1][:3]
    top_feat = [feature_cols[i] for i in top_idx]

    recs = [f"**{dataset_label}:** The model identified "
            f"**{', '.join(top_feat)}** as the strongest predictors."]

    keyword_map = {
        "loc":               "Modules with high lines-of-code are more defect-prone. Consider splitting large files.",
        "cyclomatic":        "High cyclomatic complexity correlates with defects. Refactor complex methods.",
        "churn":             "High code churn indicates instability. Add integration tests to churned files.",
        "points_gap":        "Large story-point shortfalls signal capacity issues. Right-size sprint commitments.",
        "duration":          "Long pipeline durations precede failures. Investigate slow test suites or infra bottlenecks.",
        "velocity":          "Low sprint velocity is a leading indicator. Re-examine team capacity and dependencies.",
        "bug":               "Bug-fix commit frequency is elevated. Increase pre-merge testing coverage.",
        "day_of_week":       "Commit timing affects bug-fix likelihood. Avoid large merges late in the week.",
        "rolling_churn":     "Sustained code churn over 7 days increases failure probability. Introduce a code freeze window.",
    }
    for feat in top_feat:
        for kw, msg in keyword_map.items():
            if kw in feat.lower():
                recs.append(f"• {msg}")
                break

    return recs


# ═══════════════════════════════════════════════════════════════════════════
#  PLOTTING HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm: np.ndarray, labels: list, title: str):
    cm_df = pd.DataFrame(cm, index=[f"Actual {l}" for l in labels],
                             columns=[f"Pred {l}" for l in labels])
    fig = px.imshow(
        cm_df, text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual", color="Count"),
        title=title,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return fig


def plot_roc_overlay(results: dict, title: str):
    from sklearn.metrics import roc_curve
    fig = go.Figure()
    for name, r in results.items():
        if r is None or r.get("y_prob") is None:
            continue
        fpr, tpr, _ = roc_curve(r["y_test"], r["y_prob"])
        auc = r.get("holdout_auc") or 0
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            name=f"{name} (AUC={auc:.3f})",
            mode="lines",
            line=dict(color=PALETTE.get(name, "gray"), width=2),
        ))
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                  line=dict(dash="dash", color="gray", width=1))
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(yanchor="bottom", y=0.05, xanchor="right", x=0.99),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def plot_model_comparison(results: dict, title: str):
    metrics_map = {
        "Balanced Acc": "cv_bal_acc_mean",
        "F1 (Macro)":   "cv_f1_mean",
        "AUC-ROC":      "cv_auc_mean",
        "MCC":          "cv_mcc_mean",
    }
    rows = []
    for mname, r in results.items():
        if r is None:
            continue
        for label, key in metrics_map.items():
            val = r.get(key, np.nan)
            if not np.isnan(val):
                rows.append({"Model": mname, "Metric": label, "Score": val})

    if not rows:
        return None

    df_plot = pd.DataFrame(rows)
    fig = px.bar(
        df_plot, x="Metric", y="Score", color="Model",
        barmode="group",
        color_discrete_map=PALETTE,
        title=title,
        range_y=[0, 1.1],
    )
    fig.add_hline(y=0.5, line_dash="dot", line_color="red",
                  annotation_text="Random baseline", annotation_position="right")
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return fig


def plot_feature_importance(feat_cols: list, importances: np.ndarray, title: str, top_n=15):
    idx  = np.argsort(importances)[::-1][:top_n]
    df_i = pd.DataFrame({
        "Feature":    [feat_cols[i] for i in idx],
        "Importance": importances[idx],
    }).sort_values("Importance")
    fig = px.bar(
        df_i, x="Importance", y="Feature", orientation="h",
        title=title,
        color="Importance",
        color_continuous_scale="Blues",
    )
    fig.update_layout(coloraxis_showscale=False,
                      margin=dict(l=20, r=20, t=40, b=20))
    return fig


def metrics_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        if r is None:
            continue
        rows.append({
            "Model":          name,
            "Bal. Accuracy":  f"{r['cv_bal_acc_mean']:.3f} ± {r['cv_bal_acc_std']:.3f}",
            "MCC":            f"{r['cv_mcc_mean']:.3f} ± {r['cv_mcc_std']:.3f}",
            "F1 (Macro)":     f"{r['cv_f1_mean']:.3f} ± {r['cv_f1_std']:.3f}",
            "AUC-ROC":        f"{r['cv_auc_mean']:.3f}" if not np.isnan(r.get("cv_auc_mean", np.nan)) else "N/A",
            "Holdout Acc.":   f"{r['holdout_accuracy']:.3f}",
            "N Samples":      r["n_samples"],
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: DATASET STATUS SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

def render_sidebar(datasets: dict, thresholds: dict) -> dict:
    st.sidebar.title("Dashboard Controls")

    st.sidebar.subheader("Alert Thresholds")
    thresholds["defect_rate"] = st.sidebar.slider(
        "Defect rate threshold", 0.05, 0.80,
        float(thresholds["defect_rate"]), 0.05,
        help="Fraction of defective modules to trigger a RED alert.",
    )
    thresholds["failure_rate"] = st.sidebar.slider(
        "CI/CD failure rate threshold", 0.05, 0.80,
        float(thresholds["failure_rate"]), 0.05,
    )
    thresholds["underperforming_rate"] = st.sidebar.slider(
        "Underperforming sprint threshold", 0.05, 0.80,
        float(thresholds["underperforming_rate"]), 0.05,
    )

    st.sidebar.subheader("Dataset Status")
    labels = {
        "D1":  "D1 – Software Defects",
        "D2":  "D2 – GitHub Issues",
        "D3":  "D3 – Agile Projects",
        "D4":  "D4 – CI/CD Logs",
        "D5":  "D5 – Sprint Velocity",
        "D6":  "D6 – FinTech Finance",
        "D7":  "D7 – PROMISE Defects",
        "D8":  "D8 – GH Archive",
        "D9":  "D9 – FinTech Repos",
        "D10": "D10 – FinTech Company Code Repo",
    }
    for key, lbl in labels.items():
        df = datasets.get(key)
        if df is not None:
            st.sidebar.success(f"✓ {lbl} ({len(df):,} rows)")
        else:
            st.sidebar.error(f"✗ {lbl} — not found")

    st.sidebar.caption(
        "Run `fetch_datasets.py` then `preprocess_data.py` "
        "to populate missing datasets."
    )
    return thresholds


# ═══════════════════════════════════════════════════════════════════════════
#  SHARED: per-dataset model panel
# ═══════════════════════════════════════════════════════════════════════════

def render_model_panel(
    ds_key: str,
    label: str,
    results_all: dict,
    feat_rec_prefix: str,
):
    results = results_all.get(ds_key)
    if results is None:
        st.info(f"Dataset {ds_key} not available or label column missing. "
                "Run preprocessing first.")
        return

    # Best model by balanced accuracy
    best_name = max(results, key=lambda k: results[k]["cv_bal_acc_mean"])
    best      = results[best_name]

    # ── Metrics table ─────────────────────────────────────────────────────
    st.subheader(f"5-Fold Cross-Validation Results ({N_CV_FOLDS} folds, mean ± std)")
    st.dataframe(metrics_table(results), use_container_width=True)
    st.caption(
        f"**Best model:** {best_name}  |  "
        f"Balanced Accuracy = {best['cv_bal_acc_mean']:.3f}  |  "
        f"MCC = {best['cv_mcc_mean']:.3f}  |  "
        f"Samples = {best['n_samples']:,}"
    )

    col_a, col_b = st.columns(2)

    # ── Confusion matrix (best model) ─────────────────────────────────────
    with col_a:
        cm     = best["confusion_matrix"]
        labels = sorted(best["class_counts"].keys())
        st.plotly_chart(
            plot_confusion_matrix(cm, labels, f"{best_name} – Confusion Matrix"),
            use_container_width=True,
        )

    # ── Feature importance (best model) ───────────────────────────────────
    with col_b:
        if best["importances"] is not None:
            st.plotly_chart(
                plot_feature_importance(
                    best["feature_cols"],
                    best["importances"],
                    f"{best_name} – Feature Importance",
                ),
                use_container_width=True,
            )

    # ── ROC overlay (all models) ───────────────────────────────────────────
    if best["is_binary"]:
        st.plotly_chart(
            plot_roc_overlay(results, f"{ds_key} – ROC Curves (Holdout)"),
            use_container_width=True,
        )

    # ── Model comparison bar chart ─────────────────────────────────────────
    fig_cmp = plot_model_comparison(results, f"{ds_key} – Model Comparison (CV)")
    if fig_cmp:
        st.plotly_chart(fig_cmp, use_container_width=True)

    # ── Recommendations ───────────────────────────────────────────────────
    if best["importances"] is not None:
        recs = recommendation_from_importance(
            best["feature_cols"], best["importances"], feat_rec_prefix
        )
        with st.expander("Automated Recommendations", expanded=True):
            for r in recs:
                st.markdown(r)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log_time("Starting main execution")
    st.set_page_config(
        page_title="AI-Enhanced FinTech PM Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Header (Rendered Early) ───────────────────────────────────────────
    st.title("AI-Enhanced Software Project Management Dashboard")
    st.caption(
        "FinTech Speed · Reliability · Risk  |  "
        "Random Forest · Decision Tree · Gradient Boosting  |  "
        f"{N_CV_FOLDS}-Fold Stratified CV"
    )
    log_time("UI Header rendered")

    # ── Load data ──────────────────────────────────────────────────────────
    with st.spinner("Loading datasets …"):
        log_time("Loading datasets...")
        datasets = load_all_datasets()
        log_time("Datasets loaded")

    # ── Train / load cached models ─────────────────────────────────────────
    with st.spinner("Preparing models (first run only — cached after) …"):
        log_time("Initializing lazy model results...")
        results_all = LazyModelResults(datasets)
        log_time("Lazy model results initialized")

    # ── Sidebar ────────────────────────────────────────────────────────────
    log_time("Rendering sidebar...")
    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds = render_sidebar(datasets, thresholds)
    log_time("Sidebar rendered")

    # ── KPIs & Alerts ─────────────────────────────────────────────────────
    log_time("Computing KPIs & Alerts...")
    kpis   = compute_kpis(datasets)
    alerts = generate_alerts(kpis, thresholds)
    log_time("KPIs & Alerts computed")

    # ══════════════════════════════════════════════════════════════════════
    #  OVERVIEW TAB
    # ══════════════════════════════════════════════════════════════════════
    log_time("Setting up tabs...")
    (
        tab_overview, tab_reliability,
        tab_risk, tab_speed,
        tab_comparison, tab_company,
    ) = st.tabs([
        "📊 Overview & Alerts",
        "🔵 Reliability",
        "🟠 Risk",
        "🟢 Speed",
        "📈 Model Comparison",
        "🏢 Company Repo (D10)",
    ])
    log_time("Tabs configured")

    # ── Overview ──────────────────────────────────────────────────────────
    with tab_overview:
        st.subheader("Project Health KPIs")
        c1, c2, c3, c4 = st.columns(4)

        def kpi_card(col, label, key, n_key, fmt="{:.1%}"):
            val = kpis.get(key)
            n   = kpis.get(n_key, 0)
            with col:
                if val is not None:
                    st.metric(label, fmt.format(val),
                              help=f"Based on {n:,} samples.")
                else:
                    st.metric(label, "N/A")

        kpi_card(c1, "Defect Rate (D1)",          "defect_rate",      "d1_n")
        kpi_card(c2, "CI/CD Failure Rate (D4)",   "failure_rate",     "d4_n")
        kpi_card(c3, "Underperforming Sprints (D5)","under_rate",      "d5_n")
        kpi_card(c4, "Bug-Fix Rate (D9 Repos)",   "bugfix_rate",      "d9_n")

        st.divider()

        # ── Predictive Alert Panel ─────────────────────────────────────────
        st.subheader("Predictive Alert System")
        if not alerts:
            st.success("✅ All indicators are within acceptable thresholds.")
        else:
            for alert in alerts:
                sev   = alert["severity"]
                icon  = "🔴" if sev == "red" else "🟡"
                color = "error" if sev == "red" else "warning"
                msg = (f"{icon} **{alert['label']}**: "
                       f"`{alert['value']:.1%}` exceeds threshold `{alert['threshold']:.0%}`\n\n"
                       f"→ *{alert['recommendation']}*")
                getattr(st, color)(msg)

        st.divider()

        # ── Summary stats table ────────────────────────────────────────────
        st.subheader("Dataset Summary")
        summary_rows = []
        ds_meta = {
            "D1":  ("Software Defects",             "reliability_target_defect", "Reliability"),
            "D2":  ("GitHub Issues",                "is_bug_issue",              "Risk/Reliability"),
            "D3":  ("Agile Projects 2024",          "speed_risk_indicator",      "Speed"),
            "D4":  ("CI/CD Pipeline Logs",          "is_failed_pipeline",        "Risk"),
            "D5":  ("Sprint Velocity",              "underperforming_sprint",    "Speed"),
            "D6":  ("FinTech Finance Dataset",      "fintech_risk_label",        "Risk"),
            "D7":  ("PROMISE Defects",              "reliability_label",         "Reliability"),
            "D8":  ("GH Archive Sample",            "has_issue_opened",          "Risk/Activity"),
            "D9":  ("FinTech Repos",                "is_bug_fix",                "Risk/Speed"),
            "D10": ("CFinTech Company Code Repo",   "is_bug_fix",                "Risk/Speed"),
        }
        for key, (name, label, domain) in ds_meta.items():
            df = datasets.get(key)
            if df is None or label not in df.columns:
                summary_rows.append({
                    "Dataset": key, "Name": name, "Domain": domain,
                    "Rows": "—", "Label": label, "Minority %": "—",
                })
                continue
            s = df[label].dropna()
            minor_pct = (
                f"{s.value_counts().min() / len(s) * 100:.1f}%"
                if s.nunique() > 1 else "single class"
            )
            summary_rows.append({
                "Dataset": key, "Name": name, "Domain": domain,
                "Rows": f"{len(df):,}", "Label": label, "Minority %": minor_pct,
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════════════════
    #  RELIABILITY TAB (D1 + D7)
    # ══════════════════════════════════════════════════════════════════════
    with tab_reliability:
        st.header("Reliability Modelling – Defect Prediction")

        sub_d1, sub_d7 = st.tabs(["D1 – Software Defect Dataset", "D7 – PROMISE Benchmark"])

        with sub_d1:
            df_d1 = datasets.get("D1")
            if df_d1 is not None and "reliability_target_defect" in df_d1.columns:
                vc = df_d1["reliability_target_defect"].value_counts()
                fig_cls = px.bar(
                    x=["Non-defective", "Defective"],
                    y=[vc.get(0, 0), vc.get(1, 0)],
                    labels={"x": "Class", "y": "Count"},
                    title="D1 – Defect Class Distribution",
                    color=["Non-defective", "Defective"],
                    color_discrete_map={"Defective": "#d62728", "Non-defective": "#1b6ca8"},
                )
                st.plotly_chart(fig_cls, use_container_width=True)
            render_model_panel("D1", "reliability_target_defect", results_all, "D1 Reliability")

        with sub_d7:
            st.markdown(
                "**PROMISE benchmark** (CM1, KC1, KC2, PC1 — NASA datasets) "
                "validates the reliability model against a well-established "
                "defect prediction benchmark used widely in software engineering research."
            )
            render_model_panel("D7", "reliability_label", results_all, "D7 PROMISE Benchmark")

    # ══════════════════════════════════════════════════════════════════════
    #  RISK TAB (D4 + D9)
    # ══════════════════════════════════════════════════════════════════════
    with tab_risk:
        st.header("Risk Modelling – CI/CD Failures & Bug-Fix Patterns")

        sub_d4, sub_d9 = st.tabs(["D4 – CI/CD Pipeline Logs", "D9 – FinTech Repos (GitHub API)"])

        with sub_d4:
            df_d4 = datasets.get("D4")
            if df_d4 is not None:
                dur_col = next(
                    (c for c in ["pipeline_duration_min", "pipeline_duration_minutes"]
                     if c in df_d4.columns), None
                )
                if dur_col and "is_failed_pipeline" in df_d4.columns:
                    fig_sc = px.box(
                        df_d4, x="is_failed_pipeline", y=dur_col,
                        labels={"is_failed_pipeline": "Failed", dur_col: "Duration (min)"},
                        title="Pipeline Duration by Failure Status",
                        color="is_failed_pipeline",
                        color_discrete_map={0: "#1b6ca8", 1: "#d62728"},
                    )
                    st.plotly_chart(fig_sc, use_container_width=True)
            render_model_panel("D4", "is_failed_pipeline", results_all, "D4 CI/CD Risk")

        with sub_d9:
            df_d9 = datasets.get("D9")
            if df_d9 is not None and "churn" in df_d9.columns and "is_bug_fix" in df_d9.columns:
                fig_churn = px.histogram(
                    df_d9, x="churn", color="is_bug_fix",
                    barmode="overlay", nbins=40,
                    labels={"churn": "Code Churn (additions + deletions)",
                            "is_bug_fix": "Bug-Fix Commit"},
                    title="D9 – Churn Distribution by Commit Type",
                    color_discrete_map={0: "#1b6ca8", 1: "#d62728"},
                )
                st.plotly_chart(fig_churn, use_container_width=True)
            render_model_panel("D9", "is_bug_fix", results_all, "D9 FinTech Repos")

    # ══════════════════════════════════════════════════════════════════════
    #  SPEED TAB (D3 + D5)
    # ══════════════════════════════════════════════════════════════════════
    with tab_speed:
        st.header("Speed Modelling – Agile Sprint Performance")

        sub_d3, sub_d5 = st.tabs(["D3 – Agile Project Dataset", "D5 – Sprint Velocity"])

        with sub_d3:
            render_model_panel("D3", "speed_risk_indicator", results_all, "D3 Agile Speed")

        with sub_d5:
            df_d5 = datasets.get("D5")
            if df_d5 is not None:
                # Use points_gap (safe column) not sprint_velocity_ratio (was dropped)
                gap_col = next(
                    (c for c in ["points_gap", "sprint_velocity_pts_per_day"]
                     if c in df_d5.columns), None
                )
                if gap_col and "underperforming_sprint" in df_d5.columns:
                    fig_v = px.box(
                        df_d5, x="underperforming_sprint", y=gap_col,
                        labels={"underperforming_sprint": "Underperforming",
                                gap_col: gap_col.replace("_", " ").title()},
                        title="D5 – Sprint Feature by Performance Class",
                        color="underperforming_sprint",
                        color_discrete_map={0: "#1b6ca8", 1: "#d62728"},
                    )
                    st.plotly_chart(fig_v, use_container_width=True)
            render_model_panel("D5", "underperforming_sprint", results_all, "D5 Sprint Speed")

    # ══════════════════════════════════════════════════════════════════════
    #  MODEL COMPARISON TAB
    # ══════════════════════════════════════════════════════════════════════
    with tab_comparison:
        st.header("Cross-Dataset Model Comparison")
        st.markdown(
            "Each bar shows the **5-fold CV mean** for that metric. "
            "Error bars show ±1 standard deviation. "
            "The red dashed line marks the random-baseline (0.5)."
        )

        comparison_targets = {
            "D1 – Reliability":   "D1",
            "D4 – CI/CD Risk":    "D4",
            "D5 – Sprint Speed":  "D5",
            "D7 – PROMISE":       "D7",
            "D9 – FinTech Repos": "D9",
        }
        for title, key in comparison_targets.items():
            r = results_all.get(key)
            if r is None:
                continue
            st.subheader(title)
            fig = plot_model_comparison(r, f"{title} – RF vs DT vs GBM")
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(metrics_table(r), use_container_width=True, hide_index=True)
            st.divider()

        # Aggregated best-model summary
        st.subheader("Best Model Per Dataset (Balanced Accuracy)")
        agg_rows = []
        for title, key in comparison_targets.items():
            r = results_all.get(key)
            if not r:
                continue
            best = max(r, key=lambda k: r[k]["cv_bal_acc_mean"])
            agg_rows.append({
                "Dataset":              title,
                "Best Model":           best,
                "Bal. Accuracy (CV)":   f"{r[best]['cv_bal_acc_mean']:.3f} ± {r[best]['cv_bal_acc_std']:.3f}",
                "MCC (CV)":             f"{r[best]['cv_mcc_mean']:.3f}",
                "AUC-ROC (Holdout)":    f"{r[best]['holdout_auc']:.3f}" if r[best]["holdout_auc"] else "N/A",
            })
        if agg_rows:
            st.dataframe(pd.DataFrame(agg_rows), use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════════════════
    #  COMPANY REPO TAB (D10)
    # ══════════════════════════════════════════════════════════════════════
    with tab_company:
        st.header("Company POS Android Repo – Bug-Fix Commit Analysis (D10)")
        st.markdown(
            "This section uses **real commit history** from the company's FinTech POS "
            "Android application, providing domain-authentic validation of the "
            "AI-enhanced project management framework."
        )

        df_d10 = datasets.get("D10")
        if df_d10 is None:
            st.warning(
                "D10 dataset not available. "
                "Run `fetch_datasets.py --company-repo /path/to/repo` "
                "then `preprocess_data.py` to generate this dataset."
            )
        else:
            col_a, col_b = st.columns(2)

            with col_a:
                if "churn" in df_d10.columns:
                    fig_c = px.histogram(
                        df_d10, x="churn",
                        nbins=30, title="Code Churn Distribution",
                        labels={"churn": "Churn (additions + deletions)"},
                        color_discrete_sequence=["#1b6ca8"],
                    )
                    st.plotly_chart(fig_c, use_container_width=True)

            with col_b:
                if "is_bug_fix" in df_d10.columns:
                    vc = df_d10["is_bug_fix"].value_counts()
                    fig_b = px.pie(
                        values=[vc.get(0, 0), vc.get(1, 0)],
                        names=["Feature/Chore", "Bug-Fix"],
                        title="Commit Type Distribution",
                        color_discrete_map={"Bug-Fix": "#d62728",
                                            "Feature/Chore": "#1b6ca8"},
                    )
                    st.plotly_chart(fig_b, use_container_width=True)

            if "day_of_week" in df_d10.columns and "is_bug_fix" in df_d10.columns:
                day_labels = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
                df_dow = df_d10.copy()
                df_dow["day_name"] = df_dow["day_of_week"].map(day_labels)
                fig_dow = px.histogram(
                    df_dow, x="day_name", color="is_bug_fix",
                    barmode="group",
                    title="Bug-Fix Commits by Day of Week",
                    category_orders={"day_name": list(day_labels.values())},
                    labels={"day_name": "Day", "is_bug_fix": "Bug-Fix"},
                    color_discrete_map={0: "#1b6ca8", 1: "#d62728"},
                )
                st.plotly_chart(fig_dow, use_container_width=True)

            render_model_panel("D10", "is_bug_fix", results_all, "D10 FinTech Company Code Repo")


if __name__ == "__main__":
    main()
    log_time("Dashboard execution complete")