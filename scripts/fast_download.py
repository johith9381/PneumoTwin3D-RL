import os
import sys
import time
import zipfile
import shutil
import concurrent.futures
import requests
from kagglehub.handle import parse_dataset_handle
from kagglehub.http_resolver import KaggleApiV1Client, _build_dataset_download_url_path, _get_current_version

def get_fresh_gcs_url():
    client = KaggleApiV1Client()
    h = parse_dataset_handle('vbookshelf/pneumothorax-chest-xray-images-and-masks')
    version = _get_current_version(client, h)
    h = h.with_version(version)
    url_path = _build_dataset_download_url_path(h, None)
    full_url = client._build_url(url_path)
    r = requests.get(full_url, allow_redirects=False)
    loc = r.headers.get('Location')
    if not loc:
        raise RuntimeError("Failed to obtain signed redirect URL from Kaggle.")
    return loc

def download_part(part_info):
    part_idx, start_byte, end_byte, part_file = part_info
    max_retries = 10

    for attempt in range(1, max_retries + 1):
        try:
            # Check existing file size for resuming part
            current_size = os.path.getsize(part_file) if os.path.exists(part_file) else 0
            if current_size >= (end_byte - start_byte + 1):
                return part_idx, True

            part_start = start_byte + current_size
            url = get_fresh_gcs_url() if attempt > 1 else global_url
            headers = {"Range": f"bytes={part_start}-{end_byte}"}

            with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with open(part_file, "ab" if current_size > 0 else "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            return part_idx, True
        except Exception as e:
            print(f"Part {part_idx} attempt {attempt} failed: {e}. Retrying...")
            time.sleep(2)

    return part_idx, False

def main():
    global global_url
    print("=== STARTING ULTRA-FAST MULTI-THREADED DATASET DOWNLOAD ===")
    os.makedirs("data/parts", exist_ok=True)
    target_extract = "data/SIIM-ACR-real"
    zip_dest = "data/archive.zip"

    global_url = get_fresh_gcs_url()
    r = requests.head(global_url)
    total_size = int(r.headers.get('Content-Length', 0))
    print(f"Total dataset archive size: {total_size / (1024*1024*1024):.2f} GB ({total_size:,} bytes)")

    num_threads = 16
    chunk_size = (total_size + num_threads - 1) // num_threads

    parts = []
    for i in range(num_threads):
        s = i * chunk_size
        e = min(total_size - 1, (i + 1) * chunk_size - 1)
        part_path = f"data/parts/part_{i:02d}.tmp"
        parts.append((i, s, e, part_path))

    start_time = time.time()
    print(f"Spawning {num_threads} parallel download workers...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(download_part, p) for p in parts]
        for fut in concurrent.futures.as_completed(futures):
            p_idx, success = fut.result()
            if not success:
                raise RuntimeError(f"Failed to download part {p_idx}")
            elapsed = time.time() - start_time
            print(f"Completed part {p_idx+1}/{num_threads} (Elapsed: {elapsed:.1f}s)")

    print("All parts downloaded. Assembling archive.zip...")
    with open(zip_dest, "wb") as out_zip:
        for p in parts:
            part_path = p[3]
            with open(part_path, "rb") as pf:
                shutil.copyfileobj(pf, out_zip, length=8 * 1024 * 1024)

    print(f"Archive assembled: {os.path.getsize(zip_dest):,} bytes. Cleaning temporary parts...")
    shutil.rmtree("data/parts", ignore_errors=True)

    print(f"Extracting {zip_dest} to {target_extract}...")
    os.makedirs(target_extract, exist_ok=True)
    with zipfile.ZipFile(zip_dest, 'r') as zip_ref:
        zip_ref.extractall(target_extract)

    os.remove(zip_dest)
    total_elapsed = time.time() - start_time
    print(f"Dataset successfully downloaded and extracted to {target_extract} in {total_elapsed:.1f} seconds!")

if __name__ == "__main__":
    main()
