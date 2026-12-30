"""Generic multi-threaded HTTP Range resumable downloader."""
import concurrent.futures, os, sys, time, urllib.request
from pathlib import Path

def download(url: str, dst: Path, threads: int = 12):
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.url
        total = int(r.headers["Content-Length"])
    if dst.exists() and dst.stat().st_size == total:
        print(f"Already downloaded: {dst} ({total} bytes)")
        return
    part = dst.with_suffix(dst.suffix + ".part")
    with part.open("wb") as f:
        f.truncate(total)
    chunk = 8 * 1024 * 1024
    ranges = [(i, min(i + chunk - 1, total - 1)) for i in range(0, total, chunk)]
    done = [0]
    t0 = time.time()

    def fetch(lo, hi):
        for attempt in range(5):
            try:
                rq = urllib.request.Request(final_url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={lo}-{hi}"})
                with urllib.request.urlopen(rq, timeout=45) as resp:
                    data = resp.read()
                assert len(data) == hi - lo + 1
                with part.open("r+b") as f:
                    f.seek(lo)
                    f.write(data)
                done[0] += len(data)
                return
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(fetch, lo, hi) for lo, hi in ranges]
        last_p = 0
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            now = time.time()
            if now - last_p >= 5 or done[0] == total:
                mb = done[0] / (1024 * 1024)
                tot_mb = total / (1024 * 1024)
                spd = mb / max(now - t0, 0.1)
                print(f"  {mb:6.1f} / {tot_mb:6.1f} MiB ({100*done[0]/total:5.1f}%) | {spd:.2f} MiB/s", flush=True)
                last_p = now
    os.replace(part, dst)
    print(f"DONE: {dst} ({dst.stat().st_size} bytes) in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    download(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 12)
