"""
fetch_datasets.py
=================
Fetch ALL datasets for:
  AI-Enhanced Software Project Management in Fintech:
  Balancing Speed, Reliability, and Risk in Rapid Development Cycles

Sources
-------
  D1  Software Defect Prediction          (Kaggle)
  D2  GitHub Issues                       (Kaggle)
  D3  Agile Project Dataset 2024          (Kaggle)
  D4  AI-Driven CI/CD Pipeline Logs       (Kaggle)
  D5  Agile Scrum Sprint Velocity         (GitHub release zip)
  D6  Finance Dataset for FinTech         (Kaggle)
  D7  PROMISE Defect Datasets             (direct CSV – CM1, KC1, KC2, PC1)
  D8  GH Archive sample                   (public BigQuery-style dumps, 2 weeks)
  D9  FinTech GitHub repos via API        (commits + churn + bug flags)
  D10 Company repo (local)                (git log extraction – private)

Usage
-----
  pip install kaggle requests pandas pyarrow  # minimum deps
  python fetch_datasets.py [--skip-kaggle] [--skip-gharchive]
                           [--github-token TOKEN]
                           [--company-repo /path/to/repo]
"""

import argparse
import gzip
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import requests
import pandas as pd

# ── optional ────────────────────────────────────────────────────────────────
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False
    print("[WARN] kaggle not installed → pip install kaggle")


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

BASE_DIR        = Path(__file__).resolve().parent
DATA_DIR        = BASE_DIR / "data" / "raw"
LOG_FILE        = BASE_DIR / "fetch_log.json"
CHECKPOINT_FILE = BASE_DIR / "fetch_checkpoint.json"
FAILURES_FILE   = BASE_DIR / "fetch_failures.json"
MAX_RETRIES_DEFAULT = 3

KAGGLE_DATASETS = [
    ("semustafacevik/software-defect-prediction",         "D1_software_defect_prediction"),
    ("davidshinn/github-issues",                          "D2_github_issues"),
    ("digrok/agile-project-dataset-2024",                 "D3_agile_project_2024"),
    ("rahuljangir78/ai-driven-cicd-pipeline-logs-dataset","D4_cicd_pipeline_logs"),
    ("s3r1alsh0ck/finance-dataset-for-fintech-applications","D6_fintech_finance_dataset"),
]

# D5 – Agile Scrum Sprint Velocity (GitHub repo zip)
D5_REPO   = "RandulaKoralage/AgileScrumSprintVelocityDataSet"
D5_BRANCH = "master"

# D7 – PROMISE repository defect datasets (hosted CSVs)
#   Source: http://promise.site.uottawa.ca/SERepository/
PROMISE_DATASETS = {
    "cm1": "https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/cm1.csv",
    "kc1": "https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/kc1.csv",
    "kc2": "https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/kc2.csv",
    "pc1": "https://raw.githubusercontent.com/ApoorvaKrisna/NASA-promise-dataset-repository/main/pc1.csv",
}

# D8 – GH Archive: 2-week window ending yesterday (hourly JSON.gz files)
#   Each file ~10-50 MB compressed; we pull 14 days × 24 hrs = 336 files
#   Set GH_ARCHIVE_DAYS to a smaller number (e.g. 3) to reduce download size
GH_ARCHIVE_DAYS = 14
GH_ARCHIVE_HOUR = 12   # pick a fixed hour per day to keep sample manageable (noon UTC)

# D9 – FinTech GitHub repos (public, representative)
#   Chosen to cover payments, banking SDK, and open-source core-banking
FINTECH_REPOS = [
    "stripe/stripe-python",          # payments SDK – high commit activity
    "plaid/plaid-python",            # banking data API
    "supaglue-labs/supaglue",        # fintech integration platform
]
GH_API_BASE   = "https://api.github.com"
GH_PER_PAGE   = 100   # max allowed by GitHub API
GH_MAX_PAGES  = 5     # up to 500 commits per repo


# ═══════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def already_done(marker: Path) -> bool:
    """Return True if a .done marker exists – skip re-download."""
    return (marker / ".done").exists()


def mark_done(marker: Path):
    (marker / ".done").touch()


def log_result(results: dict, key: str, status: str, note: str = ""):
    results[key] = {"status": status, "note": note, "ts": datetime.utcnow().isoformat()}
    print(f"  [{status.upper()}] {key}: {note}")


def save_log(results: dict):
    LOG_FILE.write_text(json.dumps(results, indent=2))
    print(f"\n[LOG] Summary written → {LOG_FILE}")


def gh_headers(token: str | None) -> dict:
    h = {"Accept": "application/vnd.github+json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


# ═══════════════════════════════════════════════════════════════════════════
# PROGRESS TRACKER & RETRY DOWNLOADER
# ═══════════════════════════════════════════════════════════════════════════

class ProgressTracker:
    """JSON-based checkpoint tracker for resumable dataset fetching."""

    def __init__(self, path: Path = CHECKPOINT_FILE, failures_path: Path = FAILURES_FILE):
        self._path = path
        self._failures_path = failures_path
        self._state: dict = {}
        self._failures: list = []
        self._start_time = time.time()
        self._load()

    def _load(self):
        if self._path.exists():
            try:
                self._state = json.loads(self._path.read_text())
            except Exception:
                self._state = {}
        if self._failures_path.exists():
            try:
                self._failures = json.loads(self._failures_path.read_text())
            except Exception:
                self._failures = []

    def save(self):
        self._path.write_text(json.dumps(self._state, indent=2))
        if self._failures:
            self._failures_path.write_text(json.dumps(self._failures, indent=2))

    def reset(self):
        self._state = {}
        self._failures = []
        if self._path.exists():
            self._path.unlink()
        if self._failures_path.exists():
            self._failures_path.unlink()

    def status(self, key: str) -> str:
        return self._state.get(key, {}).get("status", "pending")

    def is_done(self, key: str) -> bool:
        return self.status(key) == "completed"

    def mark(self, key: str, status: str, detail: str = ""):
        self._state[key] = {
            "status": status,
            "detail": detail,
            "ts": datetime.utcnow().isoformat(),
        }
        self.save()

    def mark_started(self, key: str):
        self.mark(key, "in_progress")

    def mark_completed(self, key: str, detail: str = ""):
        self.mark(key, "completed", detail)

    def mark_failed(self, key: str, error: str):
        self.mark(key, "failed", error)
        self._failures.append({"key": key, "error": error,
                               "ts": datetime.utcnow().isoformat()})
        self.save()

    def sub_items_done(self, key: str) -> list:
        return self._state.get(key, {}).get("sub_items", [])

    def add_sub_item(self, key: str, item: str):
        entry = self._state.setdefault(key, {"status": "in_progress", "sub_items": []})
        subs = entry.setdefault("sub_items", [])
        if item not in subs:
            subs.append(item)
        self.save()

    def failed_keys(self) -> list:
        return [k for k, v in self._state.items() if v.get("status") == "failed"]

    def print_progress(self, dataset_keys: list, label: str = "Overall"):
        done = sum(1 for k in dataset_keys if self.is_done(k))
        total = len(dataset_keys)
        elapsed = time.time() - self._start_time
        bar_len = 30
        filled = int(bar_len * done / max(total, 1))
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\n  {label}: [{bar}] {done}/{total} datasets  "
              f"({elapsed:.0f}s elapsed)")

    def print_summary(self):
        print(f"\n{'─' * 60}")
        print(f"  {'Dataset':<25} {'Status':<12} {'Detail'}")
        print(f"  {'─'*23}   {'─'*10}   {'─'*20}")
        for key, info in sorted(self._state.items()):
            st = info.get('status', '?')
            icon = {'completed': '✓', 'failed': '✗', 'in_progress': '…',
                    'skipped': '–'}.get(st, '?')
            det = (info.get('detail', '') or '')[:40]
            print(f"  {icon} {key:<23} {st:<12} {det}")
        print(f"{'─' * 60}")


def retry_download(url: str, max_retries: int = MAX_RETRIES_DEFAULT,
                   timeout: int = 60, headers: dict | None = None,
                   resume_path: Path | None = None) -> requests.Response:
    """Download with retries, exponential backoff, and optional resume."""
    hdrs = dict(headers) if headers else {}
    existing_size = 0

    if resume_path and resume_path.exists():
        existing_size = resume_path.stat().st_size
        hdrs["Range"] = f"bytes={existing_size}-"

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, headers=hdrs, timeout=timeout, stream=True)
            if resp.status_code == 416:  # Range not satisfiable → already complete
                resp.status_code = 200
                resp._content = b""
                return resp
            resp.raise_for_status()
            return resp
        except (requests.RequestException, IOError) as e:
            last_err = e
            wait = min(2 ** attempt, 30)
            print(f"    [RETRY {attempt}/{max_retries}] {type(e).__name__}: {e}  "
                  f"(waiting {wait}s)")
            time.sleep(wait)

    raise last_err


def print_step(step_num: int, total: int, label: str):
    print(f"\n[{step_num}/{total}] {label}")


# ═══════════════════════════════════════════════════════════════════════════
# D1–D6  KAGGLE DATASETS
# ═══════════════════════════════════════════════════════════════════════════

def download_kaggle_datasets(results: dict, tracker: ProgressTracker | None = None,
                             max_retries: int = MAX_RETRIES_DEFAULT):
    if not KAGGLE_AVAILABLE:
        log_result(results, "D1-D6_kaggle", "skipped", "kaggle package not installed")
        if tracker:
            tracker.mark("D1-D6_kaggle", "skipped", "kaggle not installed")
        return

    try:
        api = KaggleApi()
        api.authenticate()
    except Exception as e:
        log_result(results, "D1-D6_kaggle", "error", str(e))
        if tracker:
            tracker.mark_failed("D1-D6_kaggle", str(e))
        return

    total = len(KAGGLE_DATASETS)
    for idx, (slug, folder) in enumerate(KAGGLE_DATASETS, 1):
        target = ensure_dir(DATA_DIR / folder)
        key    = folder

        if (tracker and tracker.is_done(key)) or already_done(target):
            log_result(results, key, "skipped", "already downloaded")
            if tracker and not tracker.is_done(key):
                tracker.mark_completed(key, "already downloaded (.done marker)")
            continue

        if tracker:
            tracker.mark_started(key)
        print(f"  [{idx}/{total}] Downloading Kaggle '{slug}' …")

        last_err = None
        for attempt in range(1, max_retries + 1):
            try:
                api.dataset_download_files(slug, path=str(target), unzip=True)
                mark_done(target)
                log_result(results, key, "ok", f"saved to {target}")
                if tracker:
                    tracker.mark_completed(key, f"saved to {target}")
                last_err = None
                break
            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    wait = min(2 ** attempt, 30)
                    print(f"    [RETRY {attempt}/{max_retries}] {e} (waiting {wait}s)")
                    time.sleep(wait)

        if last_err:
            log_result(results, key, "error", str(last_err))
            if tracker:
                tracker.mark_failed(key, str(last_err))


# ═══════════════════════════════════════════════════════════════════════════
# D5  AGILE SPRINT VELOCITY (GitHub zip)
# ═══════════════════════════════════════════════════════════════════════════

def download_d5_sprint_velocity(results: dict, tracker: ProgressTracker | None = None,
                                max_retries: int = MAX_RETRIES_DEFAULT):
    key = "D5_sprint_velocity"
    target = ensure_dir(DATA_DIR / "D5_agile_sprint_velocity")

    if (tracker and tracker.is_done(key)) or already_done(target):
        log_result(results, key, "skipped", "already downloaded")
        if tracker and not tracker.is_done(key):
            tracker.mark_completed(key, "already downloaded (.done marker)")
        return

    if tracker:
        tracker.mark_started(key)

    url = f"https://github.com/{D5_REPO}/archive/refs/heads/{D5_BRANCH}.zip"
    try:
        print(f"  [INFO] Downloading D5 from {url} …")
        resp = retry_download(url, max_retries=max_retries, timeout=60)
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            z.extractall(target)
        mark_done(target)
        log_result(results, key, "ok", str(target))
        if tracker:
            tracker.mark_completed(key, str(target))
    except Exception as e:
        log_result(results, key, "error", str(e))
        if tracker:
            tracker.mark_failed(key, str(e))


# ═══════════════════════════════════════════════════════════════════════════
# D7  PROMISE DEFECT DATASETS
# ═══════════════════════════════════════════════════════════════════════════

def download_promise_datasets(results: dict, tracker: ProgressTracker | None = None,
                              max_retries: int = MAX_RETRIES_DEFAULT):
    """
    Download 4 NASA PROMISE defect datasets (CM1, KC1, KC2, PC1).

    Columns of interest (common across PROMISE datasets):
      loc, v(g), ev(g), iv(g), n, v, l, d, i, e, b, t,
      lOCode, lOComment, lOBlank, locCodeAndComment,
      uniq_Op, uniq_Opnd, total_Op, total_Opnd,
      branchCount, defects (bool label)

    Mapping to thesis schema:
      defects == True  →  reliability_label = 1  (defect-prone module)
      defects == False →  reliability_label = 0
      loc, v(g)        →  complexity proxies (speed/risk features)
    """
    key = "D7_promise"
    target = ensure_dir(DATA_DIR / "D7_promise_defects")

    if (tracker and tracker.is_done(key)) or already_done(target):
        log_result(results, key, "skipped", "already downloaded")
        if tracker and not tracker.is_done(key):
            tracker.mark_completed(key, "already downloaded (.done marker)")
        return

    if tracker:
        tracker.mark_started(key)

    already_fetched = tracker.sub_items_done(key) if tracker else []
    frames = []
    total_sub = len(PROMISE_DATASETS)

    for idx, (name, url) in enumerate(PROMISE_DATASETS.items(), 1):
        csv_path = target / f"{name}.csv"

        # Skip sub-items already fetched in a prior run
        if name in already_fetched and csv_path.exists():
            print(f"  [{idx}/{total_sub}] PROMISE '{name}' ✓ (checkpoint)")
            df = pd.read_csv(csv_path)
            frames.append(df)
            continue

        try:
            print(f"  [{idx}/{total_sub}] Downloading PROMISE '{name}' …")
            resp = retry_download(url, max_retries=max_retries, timeout=30)
            csv_path.write_bytes(resp.content)

            df = pd.read_csv(csv_path)

            # Normalise label column (True/False or yes/no → int)
            if "defects" in df.columns:
                df["reliability_label"] = (
                    df["defects"].astype(str).str.lower()
                    .map({"true": 1, "false": 0, "yes": 1, "no": 0, "1": 1, "0": 0})
                    .fillna(0).astype(int)
                )
            df["source_dataset"] = name
            frames.append(df)

            if tracker:
                tracker.add_sub_item(key, name)
            print(f"    ✓ {name} ({len(df)} rows)")

        except Exception as e:
            log_result(results, f"D7_promise_{name}", "error", str(e))

    if frames:
        merged = pd.concat(frames, ignore_index=True)
        out = target / "promise_merged.csv"
        merged.to_csv(out, index=False)
        mark_done(target)
        detail = f"{len(merged)} rows, {len(frames)} datasets → {out}"
        log_result(results, key, "ok", detail)
        if tracker:
            tracker.mark_completed(key, detail)
    else:
        log_result(results, key, "error", "no data downloaded")
        if tracker:
            tracker.mark_failed(key, "no data downloaded")


# ═══════════════════════════════════════════════════════════════════════════
# D8  GH ARCHIVE SAMPLE
# ═══════════════════════════════════════════════════════════════════════════

def download_gh_archive(results: dict, tracker: ProgressTracker | None = None,
                        max_retries: int = MAX_RETRIES_DEFAULT):
    """
    Download a 2-week GH Archive sample (one hour per day).

    GH Archive format: https://www.gharchive.org/
    File URL pattern:  https://data.gharchive.org/YYYY-MM-DD-H.json.gz

    Events extracted:
      PushEvent   → commits_per_hour, repo_name, org
      IssuesEvent → issue_action (opened/closed), label
      PullRequestEvent → pr_action (opened/closed/merged)

    Output: D8_gh_archive/gh_archive_sample.csv
      columns: date, hour, repo, org, event_type,
               commits_count, issue_action, pr_action
    """
    key = "D8_gh_archive"
    target = ensure_dir(DATA_DIR / "D8_gh_archive")

    if (tracker and tracker.is_done(key)) or already_done(target):
        log_result(results, key, "skipped", "already downloaded")
        if tracker and not tracker.is_done(key):
            tracker.mark_completed(key, "already downloaded (.done marker)")
        return

    if tracker:
        tracker.mark_started(key)

    already_fetched = tracker.sub_items_done(key) if tracker else []

    end_date   = datetime.utcnow().date() - timedelta(days=1)
    start_date = end_date - timedelta(days=GH_ARCHIVE_DAYS - 1)
    rows       = []
    errors     = []
    total_days = GH_ARCHIVE_DAYS
    day_num    = 0

    current = start_date
    while current <= end_date:
        day_num += 1
        date_str = current.strftime("%Y-%m-%d")
        url      = f"https://data.gharchive.org/{date_str}-{GH_ARCHIVE_HOUR}.json.gz"

        # Skip days already fetched in a prior run
        if date_str in already_fetched:
            print(f"  [{day_num}/{total_days}] GH Archive {date_str} ✓ (checkpoint)")
            # Reload previously saved day-file if it exists
            day_csv = target / f"day_{date_str}.csv"
            if day_csv.exists():
                df_day = pd.read_csv(day_csv)
                rows.extend(df_day.to_dict("records"))
            current += timedelta(days=1)
            continue

        try:
            print(f"  [{day_num}/{total_days}] GH Archive {date_str} hour={GH_ARCHIVE_HOUR} …")
            resp = retry_download(url, max_retries=max_retries, timeout=120)

            day_rows = []
            with gzip.open(io.BytesIO(resp.content), "rt", encoding="utf-8",
                           errors="replace") as f:
                for line in f:
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    etype  = ev.get("type", "")
                    repo   = ev.get("repo", {}).get("name", "")
                    org    = ev.get("org", {}).get("login", "") if ev.get("org") else ""
                    row    = {
                        "date":        date_str,
                        "hour":        GH_ARCHIVE_HOUR,
                        "repo":        repo,
                        "org":         org,
                        "event_type":  etype,
                        "commits_count": 0,
                        "issue_action":  "",
                        "pr_action":     "",
                    }

                    if etype == "PushEvent":
                        row["commits_count"] = len(
                            ev.get("payload", {}).get("commits", [])
                        )
                    elif etype == "IssuesEvent":
                        row["issue_action"] = ev.get("payload", {}).get("action", "")
                    elif etype == "PullRequestEvent":
                        row["pr_action"] = ev.get("payload", {}).get("action", "")
                    else:
                        continue   # skip noise events

                    day_rows.append(row)

            # Save per-day CSV for resumability
            if day_rows:
                pd.DataFrame(day_rows).to_csv(target / f"day_{date_str}.csv", index=False)
            rows.extend(day_rows)

            if tracker:
                tracker.add_sub_item(key, date_str)
            print(f"    ✓ {date_str}: {len(day_rows)} events")

        except Exception as e:
            errors.append(f"{date_str}: {e}")

        current += timedelta(days=1)

    if rows:
        df  = pd.DataFrame(rows)
        out = target / "gh_archive_sample.csv"
        df.to_csv(out, index=False)
        mark_done(target)
        detail = f"{len(df)} events, {len(errors)} day-errors → {out}"
        log_result(results, key, "ok", detail)
        if tracker:
            tracker.mark_completed(key, detail)
    else:
        detail = f"no data. Errors: {errors}"
        log_result(results, key, "error", detail)
        if tracker:
            tracker.mark_failed(key, detail)


# ═══════════════════════════════════════════════════════════════════════════
# D9  FINTECH GITHUB REPOS VIA API
# ═══════════════════════════════════════════════════════════════════════════

def _is_bug_fix(message: str) -> bool:
    """Heuristic bug-fix flag from commit message keywords."""
    msg = message.lower()
    return any(kw in msg for kw in [
        "fix", "bug", "defect", "patch", "hotfix",
        "issue", "error", "crash", "regression", "revert",
    ])


def fetch_fintech_repos(token: str | None, results: dict,
                        tracker: ProgressTracker | None = None,
                        max_retries: int = MAX_RETRIES_DEFAULT):
    """
    For each FinTech repo, fetch up to GH_MAX_PAGES × GH_PER_PAGE commits
    via the GitHub REST API and extract:
      sha, date, author, additions, deletions, churn, is_bug_fix

    Output: D9_fintech_repos/<owner>_<repo>_commits.csv
    """
    target  = ensure_dir(DATA_DIR / "D9_fintech_repos")
    headers = gh_headers(token)
    total_repos = len(FINTECH_REPOS)

    for idx, repo_path in enumerate(FINTECH_REPOS, 1):
        owner, repo = repo_path.split("/")
        key         = f"D9_{owner}_{repo}"
        out_csv     = target / f"{owner}_{repo}_commits.csv"

        if (tracker and tracker.is_done(key)) or out_csv.exists():
            log_result(results, key, "skipped", f"{out_csv} already exists")
            if tracker and not tracker.is_done(key):
                tracker.mark_completed(key, f"{out_csv} already exists")
            continue

        if tracker:
            tracker.mark_started(key)
        print(f"  [{idx}/{total_repos}] Fetching {repo_path} …")

        rows = []
        page = 1

        while page <= GH_MAX_PAGES:
            url = (f"{GH_API_BASE}/repos/{owner}/{repo}/commits"
                   f"?per_page={GH_PER_PAGE}&page={page}")
            try:
                resp = retry_download(url, max_retries=max_retries,
                                      timeout=30, headers=headers)

                # Rate-limit handling
                if resp.status_code == 403:
                    reset_ts = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
                    wait     = max(reset_ts - int(time.time()), 1)
                    print(f"  [RATE LIMIT] sleeping {wait}s …")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                commits = resp.json()

                if not commits:
                    break   # no more pages

                for c in commits:
                    sha     = c.get("sha", "")
                    date    = (c.get("commit", {})
                                .get("author", {})
                                .get("date", ""))
                    author  = (c.get("commit", {})
                                .get("author", {})
                                .get("name", ""))
                    message = (c.get("commit", {})
                                .get("message", "")
                                .splitlines()[0])   # first line only

                    # Fetch individual commit for stats (additions/deletions)
                    stats = {}
                    try:
                        detail_resp = retry_download(
                            f"{GH_API_BASE}/repos/{owner}/{repo}/commits/{sha}",
                            max_retries=2, timeout=30, headers=headers
                        )
                        if detail_resp.ok:
                            stats = detail_resp.json().get("stats", {})
                    except Exception:
                        pass  # non-fatal: stats default to 0

                    additions = stats.get("additions", 0)
                    deletions = stats.get("deletions", 0)

                    rows.append({
                        "repo":       repo_path,
                        "sha":        sha,
                        "date":       date,
                        "author":     author,
                        "message":    message,
                        "additions":  additions,
                        "deletions":  deletions,
                        "churn":      additions + deletions,
                        "is_bug_fix": int(_is_bug_fix(message)),
                    })

                    # Be polite to the API
                    time.sleep(0.3)

                page += 1

            except Exception as e:
                log_result(results, key, "error", f"page {page}: {e}")
                if tracker:
                    tracker.mark_failed(key, f"page {page}: {e}")
                break

        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(out_csv, index=False)
            detail = f"{len(df)} commits → {out_csv}"
            log_result(results, key, "ok", detail)
            if tracker:
                tracker.mark_completed(key, detail)
        else:
            log_result(results, key, "error", "no commits fetched")
            if tracker:
                tracker.mark_failed(key, "no commits fetched")

    # Merge all repo CSVs into one file
    all_csvs = list(target.glob("*_commits.csv"))
    if all_csvs:
        merged = pd.concat([pd.read_csv(f) for f in all_csvs], ignore_index=True)
        merged_path = target / "fintech_repos_merged.csv"
        merged.to_csv(merged_path, index=False)
        log_result(results, "D9_merged", "ok",
                   f"{len(merged)} total commits → {merged_path}")


# ═══════════════════════════════════════════════════════════════════════════
# D10  COMPANY REPO (LOCAL GIT LOG EXTRACTION — MULTI-REPO, TAG-AWARE)
# ═══════════════════════════════════════════════════════════════════════════

COMPANY_GIT_LOG_FORMAT = (
    "%H|%ad|%an|%ae|%s"   # hash | date | author name | email | subject
)

REPO_CONFIG_DEFAULT = BASE_DIR / "repo_config.json"


def _run_git(args: list, cwd: Path) -> str:
    result = subprocess.run(
        ["git"] + args, cwd=str(cwd),
        capture_output=True, text=True,
        encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        err_msg = result.stderr.strip() if result.stderr else "Unknown git error"
        raise RuntimeError(err_msg)
    return result.stdout.strip() if result.stdout else ""


def load_repo_config(config_path: Path | str | None = None) -> list[dict] | None:
    """Load repo_config.json. Returns list of repo dicts or None if missing."""
    path = Path(config_path) if config_path else REPO_CONFIG_DEFAULT
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        repos = data.get("repos", [])
        if not repos:
            return None
        return repos
    except Exception as e:
        print(f"  [WARN] Failed to parse {path}: {e}")
        return None


def _get_tags(repo_path: Path) -> list[str]:
    """Return list of git tags in the repo."""
    raw = _run_git(["tag"], cwd=repo_path)
    if not raw:
        return []
    return [t.strip() for t in raw.splitlines() if t.strip()]


def _parse_numstat_block(block: str, repo_name: str, branch: str,
                         release_tag: str) -> dict | None:
    """Parse one commit block from git log --numstat output."""
    lines = block.strip().splitlines()
    if not lines:
        return None

    # First line is the formatted header
    header = lines[0]
    parts = header.split("|", 4)
    if len(parts) < 5:
        return None

    sha, date, author, email, subject = parts
    insertions = deletions = files_changed = 0

    # Remaining lines are numstat: additions\tdeletions\tfilename
    for stat_line in lines[1:]:
        stat_line = stat_line.strip()
        if not stat_line:
            continue
        stat_parts = stat_line.split("\t")
        if len(stat_parts) >= 2:
            files_changed += 1
            try:
                ins = int(stat_parts[0]) if stat_parts[0] != "-" else 0
                dels = int(stat_parts[1]) if stat_parts[1] != "-" else 0
                insertions += ins
                deletions += dels
            except ValueError:
                continue

    return {
        "sha":           sha.strip(),
        "date":          date.strip(),
        "author":        author.strip(),
        "email_domain":  email.strip().split("@")[-1] if "@" in email else "",
        "subject":       subject.strip(),
        "insertions":    insertions,
        "deletions":     deletions,
        "churn":         insertions + deletions,
        "files_changed": files_changed,
        "is_bug_fix":    int(_is_bug_fix(subject)),
        "repo_name":     repo_name,
        "branch":        branch,
        "release_tag":   release_tag,
        "source":        "company_repo",
    }


def _extract_commits_from_ref(repo_path: Path, ref: str, repo_name: str,
                               branch: str, release_tag: str) -> list[dict]:
    """Extract all commits reachable from a ref using a single git log call."""
    separator = "---COMMIT_SEPARATOR---"
    fmt = f"{COMPANY_GIT_LOG_FORMAT}{separator}"

    try:
        raw = _run_git(
            ["log", ref, f"--format={fmt}", "--numstat", "--date=iso"],
            cwd=repo_path
        )
    except RuntimeError as e:
        print(f"    [WARN] git log failed for ref '{ref}': {e}")
        return []

    if not raw:
        return []

    blocks = raw.split(separator)
    rows = []
    for block in blocks:
        if not block.strip():
            continue
        row = _parse_numstat_block(block, repo_name, branch, release_tag)
        if row:
            rows.append(row)

    return rows


def process_repo(repo_cfg: dict) -> pd.DataFrame | None:
    """Process a single repo entry from config. Returns DataFrame or None."""
    name = repo_cfg["name"]
    path = Path(repo_cfg["path"]).resolve()
    mode = repo_cfg.get("mode", "main_only")
    main_branch = repo_cfg.get("main_branch", "main")
    include_tags = repo_cfg.get("include_tags", False)

    if not (path / ".git").exists():
        print(f"  [ERROR] No .git directory at {path} — skipping '{name}'")
        return None

    print(f"  [INFO] Processing repo '{name}' ({mode}) at {path}")

    # ── Main branch commits (always first for dedup priority) ──────────
    all_rows = _extract_commits_from_ref(
        path, main_branch, name, "main", ""
    )
    print(f"    ✓ {main_branch}: {len(all_rows)} commits")

    # ── Tag commits (if configured) ───────────────────────────────────
    if include_tags and mode == "tag_and_main":
        tags = _get_tags(path)
        print(f"    Found {len(tags)} tags")
        for tag in tags:
            tag_rows = _extract_commits_from_ref(
                path, tag, name, "tag", tag
            )
            all_rows.extend(tag_rows)
            if tag_rows:
                print(f"    ✓ tag '{tag}': {len(tag_rows)} commits")

    if not all_rows:
        return None

    df = pd.DataFrame(all_rows)

    # ── SHA-based deduplication (keep first = main branch priority) ────
    before = len(df)
    df = df.drop_duplicates(subset=["sha"], keep="first")
    dupes = before - len(df)
    if dupes:
        print(f"    Deduplicated: {dupes} duplicate SHAs removed")

    print(f"    Total unique commits for '{name}': {len(df)}")
    return df


def merge_all_repos(frames: list[pd.DataFrame], target_dir: Path) -> Path:
    """Merge all repo DataFrames, global dedup, save merged CSV."""
    merged = pd.concat(frames, ignore_index=True)

    before = len(merged)
    merged = merged.drop_duplicates(subset=["sha"], keep="first")
    dupes = before - len(merged)
    if dupes:
        print(f"  [INFO] Global dedup removed {dupes} cross-repo duplicate SHAs")

    out = target_dir / "company_commits_merged.csv"
    merged.to_csv(out, index=False)
    return out


def extract_company_repos(args, results: dict,
                          tracker: ProgressTracker | None = None):
    """
    D10 entry point — multi-repo or single-repo extraction.

    Priority:
      1. --repo-config  → multi-repo config-driven mode
      2. --company-repo → legacy single-repo fallback
      3. Neither        → skip
    """
    key = "D10_company_repo"
    target = ensure_dir(DATA_DIR / "D10_company_repo")

    # ── Try config-driven multi-repo mode ─────────────────────────────
    config_path = getattr(args, "repo_config", None)
    repo_list = load_repo_config(config_path)

    if repo_list:
        if tracker and tracker.is_done(key):
            log_result(results, key, "skipped", "already completed (checkpoint)")
            return

        if tracker:
            tracker.mark_started(key)

        print(f"  [INFO] Config-driven mode: {len(repo_list)} repos")
        frames = []
        for idx, repo_cfg in enumerate(repo_list, 1):
            rname = repo_cfg.get("name", f"repo_{idx}")
            sub_key = f"D10_{rname}"

            if tracker and tracker.is_done(sub_key):
                # Load previously saved per-repo CSV
                per_repo_csv = target / f"{rname}_commits.csv"
                if per_repo_csv.exists():
                    print(f"  [{idx}/{len(repo_list)}] '{rname}' ✓ (checkpoint)")
                    frames.append(pd.read_csv(per_repo_csv))
                    continue

            print(f"  [{idx}/{len(repo_list)}] Processing '{rname}' …")
            df = process_repo(repo_cfg)
            if df is not None and not df.empty:
                per_repo_csv = target / f"{rname}_commits.csv"
                df.to_csv(per_repo_csv, index=False)
                frames.append(df)
                if tracker:
                    tracker.add_sub_item(key, rname)
                    tracker.mark_completed(sub_key, f"{len(df)} commits")
            else:
                log_result(results, sub_key, "error", "no commits extracted")
                if tracker:
                    tracker.mark_failed(sub_key, "no commits extracted")

        if frames:
            out = merge_all_repos(frames, target)
            mark_done(target)
            detail = (f"{sum(len(f) for f in frames)} total commits "
                      f"from {len(frames)} repos → {out}")
            log_result(results, key, "ok", detail)
            if tracker:
                tracker.mark_completed(key, detail)
        else:
            log_result(results, key, "error", "no data from any repo")
            if tracker:
                tracker.mark_failed(key, "no data from any repo")
        return

    # ── Legacy single-repo fallback (--company-repo) ──────────────────
    repo_path = getattr(args, "company_repo", None)
    if repo_path is None:
        log_result(results, key, "skipped",
                   "no --repo-config or --company-repo provided")
        if tracker:
            tracker.mark(key, "skipped", "not provided")
        return

    repo_path = Path(repo_path).resolve()
    if not (repo_path / ".git").exists():
        log_result(results, key, "error",
                   f"No .git directory found at {repo_path}")
        if tracker:
            tracker.mark_failed(key, f"No .git at {repo_path}")
        return

    if tracker and tracker.is_done(key):
        log_result(results, key, "skipped", "already completed (checkpoint)")
        return

    if tracker:
        tracker.mark_started(key)

    # Use new extraction with legacy-compatible output
    repo_cfg = {
        "name": repo_path.name,
        "path": str(repo_path),
        "mode": "main_only",
        "main_branch": "main",
        "include_tags": False,
    }
    df = process_repo(repo_cfg)
    if df is not None and not df.empty:
        out = target / "company_commits.csv"
        df.to_csv(out, index=False)
        mark_done(target)
        detail = f"{len(df)} commits extracted → {out}"
        log_result(results, key, "ok", detail)
        if tracker:
            tracker.mark_completed(key, detail)
    else:
        log_result(results, key, "error", "no commits extracted")
        if tracker:
            tracker.mark_failed(key, str("no commits extracted"))


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Fetch all thesis datasets")
    p.add_argument("--skip-kaggle",     action="store_true",
                   help="Skip Kaggle downloads (D1–D4, D6)")
    p.add_argument("--skip-gharchive", action="store_true",
                   help="Skip GH Archive download (D8) – large bandwidth")
    p.add_argument("--github-token",    default=None, metavar="TOKEN",
                   help="GitHub personal access token (raises rate limit to 5000/hr)")
    p.add_argument("--company-repo",    default=None, metavar="PATH",
                   help="Absolute path to local company git repo (D10, legacy single-repo)")
    p.add_argument("--repo-config",     default=None, metavar="PATH",
                   help="Path to repo_config.json for multi-repo D10 extraction")
    p.add_argument("--max-retries",     type=int, default=MAX_RETRIES_DEFAULT,
                   help=f"Max retries per download (default: {MAX_RETRIES_DEFAULT})")
    p.add_argument("--retry-failed",    action="store_true",
                   help="Only retry previously failed datasets from checkpoint")
    p.add_argument("--reset-checkpoint", action="store_true",
                   help="Clear checkpoint file and start fresh")
    return p.parse_args()


def main():
    args    = parse_args()
    results = {}
    tracker = ProgressTracker()
    retries = args.max_retries

    if args.reset_checkpoint:
        tracker.reset()
        print("[INFO] Checkpoint cleared — starting fresh.")

    if args.retry_failed:
        failed = tracker.failed_keys()
        if not failed:
            print("[INFO] No failed datasets in checkpoint. Nothing to retry.")
            return
        print(f"[INFO] Retrying {len(failed)} failed dataset(s): {failed}")
        # Reset failed items so they can be re-attempted
        for k in failed:
            tracker.mark(k, "pending")

    print("\n═══════════════════════════════════════════════════")
    print("  Thesis Dataset Fetcher — starting")
    print(f"  Output directory: {DATA_DIR}")
    print(f"  Max retries: {retries}")
    if CHECKPOINT_FILE.exists():
        print(f"  Resuming from: {CHECKPOINT_FILE}")
    print("═══════════════════════════════════════════════════\n")

    ensure_dir(DATA_DIR)

    steps_total = 6  # Kaggle, D5, D7, D8, D9, D10

    # ── D1–D6: Kaggle ──────────────────────────────────────────────────────
    if not args.skip_kaggle:
        print_step(1, steps_total, "D1–D6: Kaggle datasets")
        download_kaggle_datasets(results, tracker, retries)
    else:
        print_step(1, steps_total, "D1–D6: Kaggle (SKIPPED)")

    # ── D5: Sprint Velocity (GitHub zip) ───────────────────────────────────
    print_step(2, steps_total, "D5: Agile Sprint Velocity (GitHub zip)")
    download_d5_sprint_velocity(results, tracker, retries)

    # ── D7: PROMISE defect datasets ────────────────────────────────────────
    print_step(3, steps_total, "D7: PROMISE defect datasets")
    download_promise_datasets(results, tracker, retries)

    tracker.print_progress(list(tracker._state.keys()))

    # ── D8: GH Archive sample ─────────────────────────────────────────────
    if not args.skip_gharchive:
        print_step(4, steps_total,
                   f"D8: GH Archive ({GH_ARCHIVE_DAYS} days × 1 hour/day)")
        download_gh_archive(results, tracker, retries)
    else:
        print_step(4, steps_total, "D8: GH Archive (SKIPPED)")

    # ── D9: FinTech GitHub repos ───────────────────────────────────────────
    token = args.github_token or os.getenv("GITHUB_TOKEN")
    if not token:
        print("\n[WARN] No GitHub token → D9 capped at 60 req/hr (slow). "
              "Pass --github-token or set $GITHUB_TOKEN.\n")
    print_step(5, steps_total,
               "D9: FinTech GitHub repos (commits + churn + bug flags)")
    fetch_fintech_repos(token, results, tracker, retries)

    # ── D10: Company repo(s) ───────────────────────────────────────────────
    print_step(6, steps_total, "D10: Company repo(s) (local git log)")
    extract_company_repos(args, results, tracker)

    # ── Summary ───────────────────────────────────────────────────────────
    save_log(results)
    tracker.print_progress(list(tracker._state.keys()))
    tracker.print_summary()

    ok      = sum(1 for v in results.values() if v["status"] == "ok")
    skipped = sum(1 for v in results.values() if v["status"] == "skipped")
    errors  = sum(1 for v in results.values() if v["status"] == "error")

    print(f"\n{'═'*51}")
    print(f"  Done.  OK={ok}  Skipped={skipped}  Errors={errors}")
    print(f"  Log:        {LOG_FILE}")
    print(f"  Checkpoint: {CHECKPOINT_FILE}")
    if errors:
        print(f"  Failures:   {FAILURES_FILE}")
        print(f"  Tip: rerun with --retry-failed to retry only failed items")
    print(f"{'═'*51}\n")

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()