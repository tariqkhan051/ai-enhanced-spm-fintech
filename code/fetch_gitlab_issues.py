import gitlab
import pandas as pd
from pathlib import Path

from archive_utils import archive_if_exists

# ---------- CONFIG ----------
GITLAB_URL = "https://gitlab.com"  # change to your company's GitLab URL if self-hosted
PRIVATE_TOKEN = "YOUR_PERSONAL_ACCESS_TOKEN_HERE"  # <-- keep this secret, don't commit to GitHub
PROJECT_ID_OR_PATH = "group/project"  # e.g. "mycompany/payments-service" or numeric project ID

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = RAW_DIR / "D7_org_issues"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "org_gitlab_issues.csv"
# ----------------------------

# Connect to GitLab
gl = gitlab.Gitlab(GITLAB_URL, private_token=PRIVATE_TOKEN)

project = gl.projects.get(PROJECT_ID_OR_PATH)

all_issues = []
page = 1

while True:
    issues = project.issues.list(page=page, per_page=100, all=False)
    if not issues:
        break
    for issue in issues:
        # Fetch only metadata, NO full descriptions if you want to be extra safe
        all_issues.append({
            "id": issue.id,
            "iid": issue.iid,  # internal ID
            "title": issue.title,  # optional: you may drop this for privacy
            "state": issue.state,
            "created_at": issue.created_at,
            "updated_at": issue.updated_at,
            "closed_at": issue.closed_at,
            "labels": ",".join(issue.labels) if issue.labels else "",
            "assignee_count": len(issue.assignees) if hasattr(issue, "assignees") else 0,
            "author": issue.author["username"] if issue.author else None,
            # you can add more safe fields if needed
        })
    page += 1

df = pd.DataFrame(all_issues)

# Optional anonymization: drop title/author if you want zero PII
df = df.drop(columns=["title", "author"], errors="ignore")

archive_if_exists(OUT_CSV)
df.to_csv(OUT_CSV, index=False)
print(f"[OK] Saved {len(df)} issues to {OUT_CSV}")
