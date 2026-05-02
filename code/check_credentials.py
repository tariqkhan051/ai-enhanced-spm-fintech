import os
import json
from pathlib import Path

print("\n── Kaggle ──────────────────────────────────")
kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
if kaggle_json.exists():
    data = json.loads(kaggle_json.read_text())
    user = data.get("username", "?")
    key  = data.get("key", "")
    print(f"  kaggle.json : FOUND  (user={user}, key=...{key[-4:]})")
else:
    print(f"  kaggle.json : NOT FOUND at {kaggle_json}")
    print(f"  --> Download from kaggle.com > Settings > API > Create New Token")
    print(f"  --> Place it at: {kaggle_json}")

ku = os.getenv("KAGGLE_USERNAME")
kk = os.getenv("KAGGLE_KEY")
if ku and kk:
    print(f"  Env vars    : SET  (KAGGLE_USERNAME={ku}, KAGGLE_KEY=...{kk[-4:]})")
else:
    print(f"  Env vars    : NOT SET (fine if kaggle.json exists above)")

print("\n── GitHub ──────────────────────────────────")

# Common env variable names for GitHub tokens
token_vars = ["GITHUB_TOKEN", "GH_TOKEN", "GIT_TOKEN"]
gt = None
found_var = None

for var in token_vars:
    val = os.getenv(var)
    if val:
        gt = val
        found_var = var
        break

if gt:
    print(f"  {found_var:<13}: SET  (...{gt[-4:]})")
else:
    print(f"  Token        : NOT SET")
    print(f"  --> Rate limit will be 60 requests/hour (unauthenticated)")
    print(f"  --> Recommended: 5000 requests/hour with token")
    print(f"  --> Generate from: https://github.com/settings/tokens")
    print(f"  --> Scope: 'public_repo' is enough for public data")

# Optional: check if GitHub CLI is authenticated
try:
    import subprocess
    result = subprocess.run(
        ["gh", "auth", "status"],
        capture_output=True,
        text=True
    )
    if result.returncode == 0:
        print("  gh CLI       : AUTHENTICATED")
    else:
        print("  gh CLI       : NOT AUTHENTICATED")
except Exception:
    print("  gh CLI       : NOT INSTALLED / SKIPPED")

print("\n── .done markers (existing raw data protection) ──")
raw_dir = Path("data/raw")
folders = [
    "D1_software_defect_prediction",
    "D2_github_issues",
    "D3_agile_project_2024",
    "D4_cicd_pipeline_logs",
    "D5_agile_sprint_velocity",
    "D6_fintech_finance_dataset",
]
for folder in folders:
    path  = raw_dir / folder
    done  = (path / ".done").exists()
    exist = path.exists()
    if not exist:
        status = "FOLDER MISSING"
    elif done:
        status = "PROTECTED (.done exists)"
    else:
        status = "WARNING - no .done marker, will re-download!"
    print(f"  {folder:<40} {status}")

print("\n── Summary ─────────────────────────────────")
ready = True
if not kaggle_json.exists() and not (ku and kk):
    print("  [BLOCKED] No Kaggle credentials found.")
    ready = False
else:
    print("  [OK] Kaggle credentials found.")

if gt:
    print("  [OK] GitHub token set.")
else:
    print("  [WARN] No GitHub token - D9 will be very slow (60 req/hr).")

missing_done = [f for f in folders if not (raw_dir / f / ".done").exists() and (raw_dir / f).exists()]
if missing_done:
    print(f"  [WARN] {len(missing_done)} folders have no .done marker - they will re-download:")
    for f in missing_done:
        print(f"         {f}")
    print(f"\n  To protect them, run these commands first:")
    for f in missing_done:
        print(f"    type nul > data\\raw\\{f}\\.done")
else:
    print("  [OK] All existing datasets are protected.")

print()