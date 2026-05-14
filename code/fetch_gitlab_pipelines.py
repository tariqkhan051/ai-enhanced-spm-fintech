import gitlab
import pandas as pd
from pathlib import Path

from archive_utils import archive_if_exists

# ---------- CONFIG ----------
GITLAB_URL = "https://gitlab.com"  # or your self-hosted URL
PRIVATE_TOKEN = "YOUR_PERSONAL_ACCESS_TOKEN_HERE"
PROJECT_ID_OR_PATH = "group/project"
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = RAW_DIR / "D8_org_cicd"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "org_gitlab_pipelines.csv"
# ----------------------------

gl = gitlab.Gitlab(GITLAB_URL, private_token=PRIVATE_TOKEN)
project = gl.projects.get(PROJECT_ID_OR_PATH)

all_pipelines = []
page = 1

while True:
    pipelines = project.pipelines.list(page=page, per_page=100, all=False)
    if not pipelines:
        break
    for p in pipelines:
        p = project.pipelines.get(p.id)
        all_pipelines.append({
            "id": p.id,
            "status": p.status,
            "ref": p.ref,
            "source": p.source,
            "created_at": p.created_at,
            "updated_at": p.updated_at,
            "duration": p.duration,  # seconds
            "web_url": p.web_url,
        })
    page += 1

df = pd.DataFrame(all_pipelines)

archive_if_exists(OUT_CSV)
df.to_csv(OUT_CSV, index=False)
print(f"[OK] Saved {len(df)} pipelines to {OUT_CSV}")
