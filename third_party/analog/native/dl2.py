"""Resumable parallel range downloader for the ClimX full-resolution NetCDF files."""
import os, sys, time, json, threading, queue
import requests

REPO = "isp-uv-es/ClimX"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
OUT = "./full"
STATE = os.path.join(OUT, "_state.json")
CHUNK = 256 * 1024 * 1024
WORKERS = 16

FILES = [
    "full/NorESM2-MM_r1i1p1f1_with_forcing_test_forcings_ssp245.nc",
    "full/NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1932_2014.nc",
    "full/NorESM2-MM_r1i1p1f1_with_forcing_train_ssp370.nc",
    "full/NorESM2-MM_r1i1p1f1_with_forcing_train_ssp585.nc",
    "full/NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc",
]


def head_size(url):
    r = requests.head(url, allow_redirects=True, timeout=60)
    return int(r.headers["Content-Length"])


def worker(q, lock, st):
    while True:
        try:
            name, idx = q.get_nowait()
        except queue.Empty:
            return
        path = os.path.join(OUT, name)
        url = BASE + name
        start, end = idx * CHUNK, min((idx + 1) * CHUNK, st[name]["size"]) - 1
        for attempt in range(8):
            try:
                r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=300)
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"status {r.status_code}")
                buf = r.content
                if len(buf) != end - start + 1:
                    raise RuntimeError(f"short {len(buf)} vs {end-start+1}")
                with lock:
                    with open(path, "r+b") as f:
                        f.seek(start)
                        f.write(buf)
                    st[name]["done"].append(idx)
                    json.dump(st, open(STATE + ".tmp", "w"))
                    os.replace(STATE + ".tmp", STATE)
                break
            except Exception as e:
                print("retry", name, idx, e, flush=True)
                time.sleep(2 * (attempt + 1))
        else:
            print("FAILED", name, idx, flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    for name in FILES:
        if name in st and not os.path.exists(os.path.join(OUT, name)):
            del st[name]  # restored metadata is not evidence that the data cache exists
        if name not in st:
            size = head_size(BASE + name)
            st[name] = {"size": size, "done": []}
            path = os.path.join(OUT, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.truncate(size)
            json.dump(st, open(STATE, "w"))
    q = queue.Queue()
    for name in FILES:
        n = (st[name]["size"] + CHUNK - 1) // CHUNK
        done = set(st[name]["done"])
        for i in range(n):
            if i not in done:
                q.put((name, i))
    print("chunks queued", q.qsize(), flush=True)
    lock = threading.Lock()
    ths = [threading.Thread(target=worker, args=(q, lock, st)) for _ in range(WORKERS)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
