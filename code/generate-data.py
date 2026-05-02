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

BASE_DIR  = Path(__file__).resolve().parent
DATA_DIR  = BASE_DIR / "data" / "raw"
LOG_FILE  = BASE_DIR / "fetch_log.json"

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
#   Mirror used: GitHub user 'klainfo' raw CSVs (widely used in lit)
PROMISE_DATASETS = {
    "cm1":  "https://raw.githubusercontent.com/klainfo/DefectData/master/CM1/CM1.csv",
    "kc1":  "https://raw.githubusercontent.com/klainfo/DefectData/master/KC1/KC1.csv",
    "kc2":  "https://raw.githubusercontent.com/klainfo/DefectData/master/KC2/KC2.csv",
    "pc1":  "https://raw.githubusercontent.com/klainfo/DefectData/master/PC1/PC1.csv",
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
# D1–D6  KAGGLE DATASETS
# ═══════════════════════════════════════════════════════════════════════════

def download_kaggle_datasets(results: dict):
    if not KAGGLE_AVAILABLE:
        log_result(results, "D1-D6_kaggle", "skipped", "kaggle package not installed")
        return

    try:
        api = KaggleApi()
        api.authenticate()
    except Exception as e:
        log_result(results, "D1-D6_kaggle", "error", str(e))
        return

    for slug, folder in KAGGLE_DATASETS:
        target = ensure_dir(DATA_DIR / folder)
        key    = folder

        if already_done(target):
            log_result(results, key, "skipped", "already downloaded (.done marker)")
            continue

        try:
            print(f"  [INFO] Downloading Kaggle '{slug}' …")
            api.dataset_download_files(slug, path=str(target), unzip=True)
            mark_done(target)
            log_result(results, key, "ok", f"saved to {target}")
        except Exception as e:
            log_result(results, key, "error", str(e))


# ═══════════════════════════════════════════════════════════════════════════
# D5  AGILE SPRINT VELOCITY (GitHub zip)
# ═══════════════════════════════════════════════════════════════════════════

def download_d5_sprint_velocity(results: dict):
    target = ensure_dir(DATA_DIR / "D5_agile_sprint_velocity")

    if already_done(target):
        log_result(results, "D5_sprint_velocity", "skipped", "already downloaded")
        return

    url = f"https://github.com/{D5_REPO}/archive/refs/heads/{D5_BRANCH}.zip"
    try:
        print(f"  [INFO] Downloading D5 from {url} …")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            z.extractall(target)
        mark_done(target)
        log_result(results, "D5_sprint_velocity", "ok", str(target))
    except Exception as e:
        log_result(results, "D5_sprint_velocity", "error", str(e))


# ═══════════════════════════════════════════════════════════════════════════
# D7  PROMISE DEFECT DATASETS
# ═══════════════════════════════════════════════════════════════════════════

def download_promise_datasets(results: dict):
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
    target = ensure_dir(DATA_DIR / "D7_promise_defects")

    if already_done(target):
        log_result(results, "D7_promise", "skipped", "already downloaded")
        return

    frames = []
    for name, url in PROMISE_DATASETS.items():
        try:
            print(f"  [INFO] Downloading PROMISE '{name}' …")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()

            csv_path = target / f"{name}.csv"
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

        except Exception as e:
            log_result(results, f"D7_promise_{name}", "error", str(e))

    if frames:
        merged = pd.concat(frames, ignore_index=True)
        out = target / "promise_merged.csv"
        merged.to_csv(out, index=False)
        mark_done(target)
        log_result(results, "D7_promise", "ok",
                   f"{len(merged)} rows, {len(frames)} datasets → {out}")
    else:
        log_result(results, "D7_promise", "error", "no data downloaded")


# ═══════════════════════════════════════════════════════════════════════════
# D8  GH ARCHIVE SAMPLE
# ═══════════════════════════════════════════════════════════════════════════

def download_gh_archive(results: dict):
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
    target = ensure_dir(DATA_DIR / "D8_gh_archive")

    if already_done(target):
        log_result(results, "D8_gh_archive", "skipped", "already downloaded")
        return

    end_date   = datetime.utcnow().date() - timedelta(days=1)
    start_date = end_date - timedelta(days=GH_ARCHIVE_DAYS - 1)
    rows       = []
    errors     = []

    current = start_date
    while current <= end_date:
        date_str = current.strftime("%Y-%m-%d")
        url      = f"https://data.gharchive.org/{date_str}-{GH_ARCHIVE_HOUR}.json.gz"

        try:
            print(f"  [INFO] GH Archive {date_str} hour={GH_ARCHIVE_HOUR} …")
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()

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

                    rows.append(row)

        except Exception as e:
            errors.append(f"{date_str}: {e}")

        current += timedelta(days=1)

    if rows:
        df  = pd.DataFrame(rows)
        out = target / "gh_archive_sample.csv"
        df.to_csv(out, index=False)
        mark_done(target)
        log_result(results, "D8_gh_archive", "ok",
                   f"{len(df)} events, {len(errors)} day-errors → {out}")
    else:
        log_result(results, "D8_gh_archive", "error",
                   f"no data. Errors: {errors}")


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


def fetch_fintech_repos(token: str | None, results: dict):
    """
    For each FinTech repo, fetch up to GH_MAX_PAGES × GH_PER_PAGE commits
    via the GitHub REST API and extract:
      sha, date, author, additions, deletions, churn, is_bug_fix

    Output: D9_fintech_repos/<owner>_<repo>_commits.csv
    """
    target  = ensure_dir(DATA_DIR / "D9_fintech_repos")
    headers = gh_headers(token)

    for repo_path in FINTECH_REPOS:
        owner, repo = repo_path.split("/")
        key         = f"D9_{owner}_{repo}"
        out_csv     = target / f"{owner}_{repo}_commits.csv"

        if out_csv.exists():
            log_result(results, key, "skipped", f"{out_csv} already exists")
            continue

        rows = []
        page = 1

        while page <= GH_MAX_PAGES:
            url = (f"{GH_API_BASE}/repos/{owner}/{repo}/commits"
                   f"?per_page={GH_PER_PAGE}&page={page}")
            try:
                resp = requests.get(url, headers=headers, timeout=30)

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
                    detail_resp = requests.get(
                        f"{GH_API_BASE}/repos/{owner}/{repo}/commits/{sha}",
                        headers=headers, timeout=30
                    )
                    if detail_resp.ok:
                        stats = detail_resp.json().get("stats", {})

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
                break

        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(out_csv, index=False)
            log_result(results, key, "ok",
                       f"{len(df)} commits → {out_csv}")
        else:
            log_result(results, key, "error", "no commits fetched")

    # Merge all repo CSVs into one file
    all_csvs = list(target.glob("*_commits.csv"))
    if all_csvs:
        merged = pd.concat([pd.read_csv(f) for f in all_csvs], ignore_index=True)
        merged_path = target / "fintech_repos_merged.csv"
        merged.to_csv(merged_path, index=False)
        log_result(results, "D9_merged", "ok",
                   f"{len(merged)} total commits → {merged_path}")


# ═══════════════════════════════════════════════════════════════════════════
# D10  COMPANY REPO (LOCAL GIT LOG EXTRACTION)
# ═══════════════════════════════════════════════════════════════════════════

COMPANY_GIT_LOG_FORMAT = (
    "%H|%ad|%an|%ae|%s"   # hash | date | author name | email | subject
)

def _run_git(args: list, cwd: Path) -> str:
    result = subprocess.run(
        ["git"] + args, cwd=str(cwd),
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip()


def extract_company_repo(repo_path: Path, results: dict):
    """
    Extract commit metadata from a local git repository.

    What is extracted (NO source code, NO file content):
      commit hash, date, author name, email domain, subject line
      → is_bug_fix flag
      → numeric stats: insertions, deletions, files changed

    The email domain (not full address) is retained for author diversity
    analysis; full email is dropped in the output CSV.

    Output: D10_company_repo/company_commits.csv
    """
    if repo_path is None:
        log_result(results, "D10_company_repo", "skipped",
                   "--company-repo not provided")
        return

    repo_path = Path(repo_path).resolve()
    if not (repo_path / ".git").exists():
        log_result(results, "D10_company_repo", "error",
                   f"No .git directory found at {repo_path}")
        return

    target = ensure_dir(DATA_DIR / "D10_company_repo")
    out    = target / "company_commits.csv"

    try:
        print(f"  [INFO] Extracting git log from {repo_path} …")

        raw = _run_git(
            ["log", f"--format={COMPANY_GIT_LOG_FORMAT}", "--date=iso"],
            cwd=repo_path
        )

        rows = []
        for line in raw.splitlines():
            parts = line.split("|", 4)
            if len(parts) < 5:
                continue
            sha, date, author, email, subject = parts

            # Fetch per-commit stat line
            stat_raw = _run_git(
                ["show", "--stat", "--format=", sha],
                cwd=repo_path
            )
            insertions = deletions = files_changed = 0
            for stat_line in stat_raw.splitlines():
                if "insertion" in stat_line or "deletion" in stat_line:
                    parts2 = stat_line.split(",")
                    for p in parts2:
                        p = p.strip()
                        if "insertion" in p:
                            insertions = int(p.split()[0])
                        elif "deletion" in p:
                            deletions = int(p.split()[0])
                        elif "file" in p and "changed" in p:
                            files_changed = int(p.split()[0])

            rows.append({
                "sha":           sha,
                "date":          date,
                "author":        author,
                "email_domain":  email.split("@")[-1] if "@" in email else "",
                "subject":       subject,
                "insertions":    insertions,
                "deletions":     deletions,
                "churn":         insertions + deletions,
                "files_changed": files_changed,
                "is_bug_fix":    int(_is_bug_fix(subject)),
                "source":        "company_repo",
            })

        df = pd.DataFrame(rows)
        df.to_csv(out, index=False)
        mark_done(target)
        log_result(results, "D10_company_repo", "ok",
                   f"{len(df)} commits extracted → {out}")

    except Exception as e:
        log_result(results, "D10_company_repo", "error", str(e))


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
                   help="Absolute path to local company git repo (D10)")
    return p.parse_args()


def main():
    args    = parse_args()
    results = {}

    print("\n═══════════════════════════════════════════════════")
    print("  Thesis Dataset Fetcher — starting")
    print(f"  Output directory: {DATA_DIR}")
    print("═══════════════════════════════════════════════════\n")

    ensure_dir(DATA_DIR)

    # ── D1–D6: Kaggle ──────────────────────────────────────────────────────
    if not args.skip_kaggle:
        print("\n[STEP] D1–D6: Kaggle datasets")
        download_kaggle_datasets(results)
    else:
        print("\n[SKIP] D1–D6: Kaggle (--skip-kaggle)")

    # ── D5: Sprint Velocity (GitHub zip) ───────────────────────────────────
    print("\n[STEP] D5: Agile Sprint Velocity (GitHub zip)")
    download_d5_sprint_velocity(results)

    # ── D7: PROMISE defect datasets ────────────────────────────────────────
    print("\n[STEP] D7: PROMISE defect datasets")
    download_promise_datasets(results)

    # ── D8: GH Archive sample ─────────────────────────────────────────────
    if not args.skip_gharchive:
        print(f"\n[STEP] D8: GH Archive ({GH_ARCHIVE_DAYS} days × 1 hour/day)")
        download_gh_archive(results)
    else:
        print("\n[SKIP] D8: GH Archive (--skip-gharchive)")

    # ── D9: FinTech GitHub repos ───────────────────────────────────────────
    token = args.github_token or os.getenv("GITHUB_TOKEN")
    if not token:
        print("\n[WARN] No GitHub token → D9 capped at 60 req/hr (slow). "
              "Pass --github-token or set $GITHUB_TOKEN.\n")
    print("\n[STEP] D9: FinTech GitHub repos (commits + churn + bug flags)")
    fetch_fintech_repos(token, results)

    # ── D10: Company repo ──────────────────────────────────────────────────
    print("\n[STEP] D10: Company repo (local git log)")
    extract_company_repo(args.company_repo, results)

    # ── Summary ───────────────────────────────────────────────────────────
    save_log(results)
    ok      = sum(1 for v in results.values() if v["status"] == "ok")
    skipped = sum(1 for v in results.values() if v["status"] == "skipped")
    errors  = sum(1 for v in results.values() if v["status"] == "error")

    print(f"\n{'═'*51}")
    print(f"  Done.  OK={ok}  Skipped={skipped}  Errors={errors}")
    print(f"  Log: {LOG_FILE}")
    print(f"{'═'*51}\n")

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()