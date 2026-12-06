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

def download_chunk(args):
    idx, s, e, part_file, total_chunks = args
    max_retries = 15
    for attempt in range(1, max_retries + 1):
        try:
            curr_len = os.path.getsize(part_file) if os.path.exists(part_file) else 0
            if curr_len >= (e - s + 1):
                return idx, True

            part_s = s + curr_len
            headers = {"Range": f"bytes={part_s}-{e}"}
            # Use connection pooling session
            session = requests.Session()
            with session.get(global_url, headers=headers, stream=True, timeout=45) as resp:
                resp.raise_for_status()
                with open(part_file, "ab" if curr_len > 0 else "wb") as f:
                    for c in resp.iter_content(chunk_size=512 * 1024):
                        if c:
                            f.write(c)
            return idx, True
        except Exception as ex:
            time.sleep(1)
    return idx, False

def main():
    global global_url
    print("=== STARTING 64-WORKER HIGH-THROUGHPUT DATASET DOWNLOAD ===")
    parts_dir = "data/parts_64"
    os.makedirs(parts_dir, exist_ok=True)
    target_extract = "data/SIIM-ACR-real"
    zip_dest = "data/archive.zip"

    global_url = get_fresh_gcs_url()
    r = requests.head(global_url)
    total_size = int(r.headers.get('Content-Length', 0))
    print(f"Archive Total Size: {total_size / (1024*1024*1024):.2f} GB ({total_size:,} bytes)")

    num_chunks = 64
    chunk_size = (total_size + num_chunks - 1) // num_chunks

    tasks = []
    for i in range(num_chunks):
        s = i * chunk_size
        e = min(total_size - 1, (i + 1) * chunk_size - 1)
        part_path = os.path.join(parts_dir, f"chunk_{i:03d}.tmp")
        tasks.append((i, s, e, part_path, num_chunks))

    t0 = time.time()
    print(f"Launching {num_chunks} parallel download streams...")

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_chunks) as executor:
        futures = {executor.submit(download_chunk, t): t[0] for t in tasks}
        for fut in concurrent.futures.as_completed(futures):
            c_idx, ok = fut.result()
            if not ok:
                raise RuntimeError(f"Chunk {c_idx} failed.")
            completed += 1
            elapsed = time.time() - t0
            rate = ((completed * chunk_size) / (1024 * 1024)) / max(1.0, elapsed)
            print(f"Progress: [{completed:02d}/{num_chunks}] chunks finished | Elapsed: {elapsed:.1f}s | Speed: ~{rate:.1f} MB/s")

    print(f"\nAll 64 chunks downloaded in {time.time() - t0:.1f}s. Assembling {zip_dest}...")
    with open(zip_dest, "wb") as out_f:
        for t in tasks:
            with open(t[3], "rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)

    shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"Archive assembled: {os.path.getsize(zip_dest):,} bytes. Extracting into {target_extract}...")
    
    os.makedirs(target_extract, exist_ok=True)
    with zipfile.ZipFile(zip_dest, 'r') as zf:
        zf.extractall(target_extract)

    os.remove(zip_dest)
    print(f"DONE! Dataset successfully extracted to {target_extract} in {time.time() - t0:.1f}s total.")

if __name__ == "__main__":
    main()
