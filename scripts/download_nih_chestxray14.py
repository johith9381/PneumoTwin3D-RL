import os
import sys
import time
import zipfile
import shutil
import concurrent.futures
import requests
from pathlib import Path
from kagglehub.handle import parse_dataset_handle
from kagglehub.http_resolver import KaggleApiV1Client, _build_dataset_download_url_path

DEST_DIR = Path("data/NIH-ChestXray14")
PARTS_DIR = Path("data/nih_parts")
ZIP_PATH = Path("data/nih_archive.zip")

def get_fresh_url(slug: str, version: int, filename: str = None) -> str:
    client = KaggleApiV1Client()
    h = parse_dataset_handle(slug).with_version(version)
    url_path = _build_dataset_download_url_path(h, filename)
    full_url = client._build_url(url_path)
    r = requests.get(full_url, allow_redirects=False, timeout=20)
    loc = r.headers.get("Location")
    if not loc:
        r2 = requests.get(full_url, allow_redirects=True, timeout=20)
        r2.raise_for_status()
        return r2.url
    return loc

def download_metadata():
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    client = KaggleApiV1Client()
    h = parse_dataset_handle("nih-chest-xrays/data").with_version(3)
    for fname in ["Data_Entry_2017.csv", "BBox_List_2017.csv", "train_val_list.txt", "test_list.txt"]:
        out_path = DEST_DIR / fname
        if out_path.exists() and out_path.stat().st_size > 1000:
            print(f"Metadata already exists: {out_path}")
            continue
        url = client._build_url(_build_dataset_download_url_path(h, fname))
        r = requests.get(url, allow_redirects=True, timeout=30)
        r.raise_for_status()
        out_path.write_bytes(r.content)
        print(f"Downloaded metadata: {out_path} ({len(r.content):,} bytes)")

def download_part(part_info):
    part_idx, start_byte, end_byte, part_file, initial_url = part_info
    for attempt in range(1, 12):
        try:
            current_size = os.path.getsize(part_file) if os.path.exists(part_file) else 0
            expected_size = end_byte - start_byte + 1
            if current_size >= expected_size:
                return part_idx, True
            part_start = start_byte + current_size
            url = initial_url if attempt == 1 else get_fresh_url("khanfashee/nih-chest-x-ray-14-224x224-resized", 3)
            headers = {"Range": f"bytes={part_start}-{end_byte}"}
            with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with open(part_file, "ab" if current_size > 0 else "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            return part_idx, True
        except Exception as e:
            print(f"Part {part_idx} attempt {attempt} failed: {e}", flush=True)
            time.sleep(2)
    return part_idx, False

def main():
    t0 = time.time()
    print("=== DOWNLOADING NIH CHESTX-RAY14 METADATA & 112,120 IMAGES ===", flush=True)
    download_metadata()

    if len(list(DEST_DIR.rglob("*.png"))) >= 112000:
        print("All 112,120 NIH images already extracted.")
        return

    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    initial_url = get_fresh_url("khanfashee/nih-chest-x-ray-14-224x224-resized", 3)
    head = requests.head(initial_url, timeout=20)
    total_size = int(head.headers.get("Content-Length", 0))
    print(f"Archive size: {total_size / (1024**3):.2f} GB ({total_size:,} bytes)", flush=True)

    num_threads = 16
    chunk_size = (total_size + num_threads - 1) // num_threads
    parts = []
    for i in range(num_threads):
        s = i * chunk_size
        e = min(total_size - 1, (i + 1) * chunk_size - 1)
        parts.append((i, s, e, str(PARTS_DIR / f"part_{i:02d}.tmp"), initial_url))

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as ex:
        futs = [ex.submit(download_part, p) for p in parts]
        for fut in concurrent.futures.as_completed(futs):
            idx, ok = fut.result()
            if not ok:
                raise RuntimeError(f"Failed downloading part {idx}")
            print(f"Completed part {idx + 1}/{num_threads} ({time.time() - t0:.1f}s)", flush=True)

    print("Assembling archive...", flush=True)
    with open(ZIP_PATH, "wb") as out_f:
        for p in parts:
            with open(p[3], "rb") as pf:
                shutil.copyfileobj(pf, out_f, length=8 * 1024 * 1024)
    shutil.rmtree(PARTS_DIR, ignore_errors=True)

    print(f"Extracting {ZIP_PATH} to {DEST_DIR}...", flush=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DEST_DIR)
    ZIP_PATH.unlink(missing_ok=True)

    n_imgs = len(list(DEST_DIR.rglob("*.png")))
    print(f"Done in {time.time() - t0:.1f}s! Extracted {n_imgs:,} NIH ChestX-ray14 images.", flush=True)

if __name__ == "__main__":
    main()
