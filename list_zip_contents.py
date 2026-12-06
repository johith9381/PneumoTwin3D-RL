import zipfile
from pathlib import Path

zip_path = Path("RL_project_complete.zip")
with zipfile.ZipFile(zip_path, "r") as zipf:
    infolist = zipf.infolist()
    print(f"=== UNZIP -L ON RL_project_complete.zip ===")
    print(f"Total Entries: {len(infolist)}")
    print(f"Total Compressed Size: {zip_path.stat().st_size / (1024*1024):.2f} MB ({zip_path.stat().st_size:,} bytes)\n")
    hdr = f"{'File Name':<65} | {'Uncompressed Size':<18} | {'Compressed Size'}"
    print(hdr)
    print("-" * len(hdr))
    for info in sorted(infolist, key=lambda x: x.filename):
        print(f"{info.filename:<65} | {info.file_size:>14,} bytes | {info.compress_size:>12,} bytes")
