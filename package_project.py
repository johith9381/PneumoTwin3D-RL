import os
import zipfile
import hashlib
from pathlib import Path

root_dir = Path("/Users/chandrashanmukhi/Documents/RL").resolve()
zip_path = root_dir / "RL_project_complete.zip"

if zip_path.exists():
    zip_path.unlink()

excluded_reasons = {}
seen_hashes = {}
included_files = []

def get_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(root_dir):
        # Exclude directories
        rel_root = Path(root).relative_to(root_dir)
        parts = rel_root.parts
        
        # Check exclusion rules
        if any(p.startswith(".") or "venv" in p or "__pycache__" in p or p == "data" for p in parts):
            continue
            
        for f in sorted(files):
            file_path = Path(root) / f
            rel_path = file_path.relative_to(root_dir)
            
            # File level exclusion rules
            if f.startswith(".") or f.endswith(".pyc") or f == ".DS_Store":
                excluded_reasons[str(rel_path)] = "OS / Cache file (.DS_Store / .pyc)"
                continue
            if f.endswith(".zip"):
                excluded_reasons[str(rel_path)] = "Existing Zip archive"
                continue
            if f in ["generate_notebooks.py", "generate_suite_all.py", "build_all_notebooks_script.py", "build_clean_notebooks.py", "make_notebooks.py", "package_project.py"]:
                excluded_reasons[str(rel_path)] = "Temporary build/packaging helper script"
                continue
                
            # Deduplication check
            file_hash = get_hash(file_path)
            if file_hash in seen_hashes:
                excluded_reasons[str(rel_path)] = f"Byte-for-byte duplicate (SHA-256 match with {seen_hashes[file_hash]})"
                continue
            seen_hashes[file_hash] = str(rel_path)
            
            zipf.write(file_path, arcname=str(rel_path))
            included_files.append((str(rel_path), file_path.stat().st_size))

# Dataset exclusion record
excluded_reasons["data/ (SIIM-ACR raw images/masks)"] = "Exceeds 500 MB limit (4.67 GB, 24,103 files, 12,047 radiographs); documented in DATASET.txt"

print(f"Archive created: {zip_path}")
print(f"Total files included: {len(included_files)}")
print(f"Total archive size: {zip_path.stat().st_size / (1024*1024):.2f} MB ({zip_path.stat().st_size} bytes)")
