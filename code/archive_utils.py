import os
import shutil
from datetime import datetime
from pathlib import Path

def archive_if_exists(output_path: Path | str) -> None:
    """
    Check if a file or directory exists. If it does, move it to an archive/ folder
    with a datetime stamp appended to its name, before it gets overwritten.
    
    Example:
      If 'results/metrics_summary.csv' exists, it is moved to:
      'results/archive/2026-05-02_20-15-30/metrics_summary.csv'
    """
    path = Path(output_path).resolve()
    
    if not path.exists():
        return
        
    # If the path is a directory and it's empty, we don't need to archive it
    if path.is_dir() and not any(path.iterdir()):
        return

    # Determine the parent directory
    parent_dir = path.parent
    
    # Check if the path is already inside an archive directory to prevent infinite recursion
    if "archive" in parent_dir.parts:
        return
        
    archive_base = parent_dir / "archive"
    
    # Generate timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    archive_dir = archive_base / timestamp
    
    archive_dir.mkdir(parents=True, exist_ok=True)
    
    dest_path = archive_dir / path.name
    
    try:
        shutil.move(str(path), str(dest_path))
        print(f"  [ARCHIVE] Existing result moved to {dest_path.relative_to(path.parents[1])}")
    except Exception as e:
        print(f"  [WARN] Failed to archive {path.name}: {e}")

def prepare_output_dir(output_dir: Path | str) -> None:
    """
    Ensure the output directory exists. If it exists and contains files,
    they will be archived individually when `archive_if_exists` is called on them.
    Alternatively, you can call archive_if_exists on the whole directory if you want
    to archive everything inside.
    """
    path = Path(output_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
