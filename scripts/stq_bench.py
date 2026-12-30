import ctypes, json, os, re, socket, subprocess as sp, sys, time, urllib.error, urllib.request as http
from pathlib import Path

# Keep Windows awake while benchmarking runs (reverts automatically on exit)
try:
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)

from monitor import Monitor, gpu, mem
from bench import grade, tests
from serve import job_for

BASE = next((ROOT / "engine/basalt").glob("*/bin/basalt.exe")).parent.parent
BINARY = BASE / "bin/basalt.exe"
PY = BASE / ".venv/Scripts/python.exe"
STQ_PACK = ROOT / "models/Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt"
STQ_SIZE = 24484660676
OPENER = http.build_opener(http.ProxyHandler({}))

PROMPTS = {
    "sustain": ("从第一天起，逐日写一部三十天的南极科考日记，每天不少于二百字，详细描写不同的观察工作，直到第三十天，不要总结。", 512),
    "code": ("用 Python 写一个完整的带类型注解和单元测试的 LRU Cache 类（双向链表 + 哈希表），支持 get、put、delete、stats 方法，代码清晰规范，直接输出代码。", 320),
    "struct": ("生成一个包含 12 个中国城市详细信息的纯 JSON 数组，每个元素包含 id、city、province、population_wan、highlights（3个字符串列表）、score（小数）。只输出 JSON，不要解释或 Markdown。", 320),
    "chat": tests["chat"],
    "python": tests["python"],
    "json": tests["json"],
    "logic": tests["logic"],
}


def cool(target=80, max_wait=120):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait:
        g = gpu()
        if g["temp"] <= target:
            return g
        time.sleep(2)
    return gpu()


def build_argv(cfg: dict) -> list[str]:
    pack = Path(cfg.get("pack", STQ_PACK))
    port = int(cfg.get("port", 18080))
    args = [
        str(BINARY), "serve", str(pack),
        "--python", str(PY),
        "--alias", cfg.get("model", "Qwen4-35B-A3B"),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--reasoning-effort", cfg.get("effort", "none"),
        "--gpu", "0",
        "--max-context", str(cfg.get("ctx", 4096)),
        "--kv", str(cfg.get("kv", "int8")),
        "--vram-reserve-mib", str(cfg.get("reserve", 384)),
        "--ram-reserve-mib", str(cfg.get("headroom", 1536)),
        "--pool-workers", str(cfg.get("threads", 5)),
        "--ple-io", str(cfg.get("ple_io", "direct")),
        "--ple-row-cache", str(cfg.get("ple_rows", 131072)),
        "--expert-cache", str(cfg.get("slots", "auto")),
        "--prefill", str(cfg.get("batch", 1024)),
        "--short-read", str(cfg.get("short_read", 8)),
        "--checkpoint-pool-mib", str(cfg.get("checkpoint_pool_mib", 128)),
        "--prompt-cache", str(cfg.get("prompt_cache", 2)),
        "--prefill-cpu-share", str(cfg.get("prefill_cpu_share", 0.25)),
    ]
    if "drafter" in cfg and cfg["drafter"]:
        args += ["--drafter", str(cfg["drafter"])]
    if "draft_vocab" in cfg and cfg["draft_vocab"]:
        args += ["--draft-vocab", str((ROOT / cfg["draft_vocab"]).resolve())]
    if "spec" in cfg and cfg["spec"] is not None:
        args += ["--spec", str(cfg["spec"])]
    if "suffix_draft" in cfg and cfg["suffix_draft"] is not None:
        args += ["--suffix-draft", str(cfg["suffix_draft"])]
    if "mtp_max_t" in cfg and cfg["mtp_max_t"] is not None:
        args += ["--mtp-max-t", str(cfg["mtp_max_t"])]
    if "relaxed_drafting" in cfg and cfg["relaxed_drafting"] is not None:
        args += ["--relaxed-drafting", str(cfg["relaxed_drafting"])]
    if "route_prior" in cfg and cfg["route_prior"] is not None:
        args += ["--route-prior", str(cfg["route_prior"])]
    if "route_tail_skip" in cfg and cfg["route_tail_skip"] is not None:
        args += ["--route-tail-skip", str(cfg["route_tail_skip"])]
    if "resident_budget_gib" in cfg and cfg["resident_budget_gib"] is not None:
        args += ["--resident-budget-gib", str(cfg["resident_budget_gib"])]
    if "adapt_swaps" in cfg and cfg["adapt_swaps"] is not None:
        args += ["--adapt-swaps", str(cfg["adapt_swaps"])]
    if "adapt_every" in cfg and cfg["adapt_every"] is not None:
        args += ["--adapt-every", str(cfg["adapt_every"])]
    if "adapt_decay" in cfg and cfg["adapt_decay"] is not None:
        args += ["--adapt-decay", str(cfg["adapt_decay"])]
    if cfg.get("placement"):
        args += ["--expert-profile", str((ROOT / cfg["placement"]).resolve())]
    if cfg.get("profile_save"):
        args += ["--expert-profile-save", str((ROOT / cfg["profile_save"]).resolve())]
    if cfg.get("lora"):
        args += ["--lora", str((ROOT / cfg["lora"]).resolve())]
    if cfg.get("mmap_experts"):
        args += ["--mmap-experts"]
    if cfg.get("profile", True):
        args += ["--profile", "--wait-stats", "--decode-timing"]
    return args


def req_json(url: str, body=None, timeout=10):
    r = http.Request(
        url,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(r, timeout=timeout) as resp:
        return json.load(resp)


def run_prompt(url: str, model: str, tag: str, prompt: str, max_tokens: int, log_path: Path, mon: Monitor, run_dir: Path, temperature: float = 0.0):
    req = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    logpos = log_path.stat().st_size if log_path.exists() else 0
    k = len(mon.rows)
    t0 = time.perf_counter()
    first = None
    out = ""
    timings = {}
    usage = {}
    finish = None

    http_req = http.Request(
        url + "/v1/chat/completions",
        data=json.dumps(req).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(http_req, timeout=300) as r, (run_dir / f"{tag}.sse").open("wb") as f:
        for line in r:
            f.write(line)
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            obj = json.loads(payload)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            if obj.get("timings"):
                timings.update(obj["timings"])
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("choices"):
                ch = obj["choices"][0]
                d = ch.get("delta", {})
                finish = ch.get("finish_reason") or finish
                if d.get("content") and first is None:
                    first = time.perf_counter()
                out += d.get("content") or ""

    dur = time.perf_counter() - t0
    time.sleep(0.45)
    stats = mon.stats(k)

    txn = ""
    if log_path.exists():
        with log_path.open("rb") as f:
            f.seek(logpos)
            txn = f.read().decode("utf-8", "replace")

    extra = {}
    for field, key in [("hit", "vram_hit_pct"), ("pcie", "pcie_pct"), ("ssd", "ssd_pct")]:
        m = re.findall(r"\b" + field + r"=([\d.]+)%", txn)
        if m:
            extra[key] = float(m[-1])
    acc_m = re.findall(r"accept(?:ed)?[=:\s]+([\d.]+)%", txn, re.I)
    if acc_m:
        extra["log_accept_pct"] = float(acc_m[-1])
    if timings.get("draft_n"):
        extra["accept_pct"] = round(100.0 * timings.get("draft_n_accepted", 0) / timings["draft_n"], 2)

    pred_n = timings.get("predicted_n") or usage.get("completion_tokens") or 0
    tg = timings.get("predicted_per_second")
    if not tg and pred_n and first is not None and (dur - (first - t0)) > 0:
        tg = round(pred_n / max(dur - (first - t0), 1e-4), 2)

    res = {
        "tag": tag,
        "prompt_n": timings.get("prompt_n") or usage.get("prompt_tokens"),
        "tokens": pred_n,
        "pp": round(timings["prompt_per_second"], 2) if timings.get("prompt_per_second") else None,
        "tg": round(tg, 2) if tg else None,
        "ttft": round(first - t0, 3) if first is not None else None,
        "dur": round(dur, 2),
        "finish": finish,
        "pass": grade(tag, out) if tag in ("chat", "python", "json", "logic") else None,
        "out_len": len(out),
        "out_preview": out[:180].replace("\n", " "),
        "timings": timings,
        **stats,
        **extra,
    }
    (run_dir / f"{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def run_experiment(name: str, cfg: dict, task_tags: list[str], temperature: float = 0.0):
    pack = Path(cfg.get("pack", STQ_PACK))
    if not pack.is_file() or pack.stat().st_size < 24_000_000_000:
        raise FileNotFoundError(f"Pack not ready: {pack}")
    cool(80)
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-stq-{name}"
    run_dir = LOGS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "server.log"
    port = int(cfg.get("port", 18080))
    url = f"http://127.0.0.1:{port}"

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))

    argv = build_argv(cfg)
    before = mem() | gpu()
    (run_dir / "command.json").write_text(json.dumps({"name": name, "cfg": cfg, "argv": argv, "before": before}, indent=2), encoding="utf-8")
    print(f"\n=== [{run_id}] start | free={before['free']}MiB vfree={before['vfree']}MiB temp={before['temp']}C ===", flush=True)

    log_f = log_path.open("wb")
    proc = sp.Popen(
        argv,
        stdout=log_f,
        stderr=sp.STDOUT,
        creationflags=sp.CREATE_NO_WINDOW,
        stdin=sp.DEVNULL,
        env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"),
    )
    job = job_for(proc)
    mon = Monitor(proc, run_dir / "resources.jsonl", job, 0)
    results = []
    startup_info = {}
    try:
        deadline = time.monotonic() + 240
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early ({proc.returncode}); check {log_path}")
            try:
                h = req_json(url + "/health", timeout=2)
                if h.get("loaded"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise TimeoutError("Server load timeout")

        # Extract startup placement summary from server.log
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        for pat, key in [
            (r"expert cache (\d+) slots, ([\d.]+) GiB", "vram_slots"),
            (r"RAM budget ([\d.]+) GiB: (\d+) of the ([\d.]+) GiB", "ram_experts"),
            (r"(\d+) of (\d+) slots", "prefilled_slots"),
        ]:
            m = re.search(pat, txt)
            if m:
                startup_info[key] = m.groups()
        print(f"  READY in {time.monotonic() - (deadline - 240):.1f}s | {startup_info}", flush=True)

        for tag in task_tags:
            if proc.poll() is not None:
                raise RuntimeError(f"Server stopped before {tag}: {mon.warning}")
            if tag in ("sustain", "code", "struct"):
                cool(77, max_wait=45)
            prompt, ntok = PROMPTS[tag]
            r = run_prompt(url, cfg.get("model", "Qwen4-35B-A3B"), tag, prompt, ntok, log_path, mon, run_dir, temperature=temperature)
            results.append(r)
            print(
                f"  [{tag:7s}] tg={r['tg']} tok/s | pp={r['pp']} | ttft={r['ttft']}s | "
                f"n={r['tokens']} | hit={r.get('vram_hit_pct')}% | acc={r.get('accept_pct') or r.get('log_accept_pct')}% | "
                f"vram={r.get('vram')} | ram={r.get('ram')} | temp={r.get('temp')}C | pass={r['pass']}",
                flush=True,
            )
    finally:
        mon.finish()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except sp.TimeoutExpired:
                proc.kill()
        if job:
            ctypes.windll.kernel32.CloseHandle(job)
        log_f.close()
        time.sleep(1.5)

    # Grab final profile / wait-stats lines from server.log
    tail_lines = [
        ln for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if any(k in ln for k in ("waitCPU", "TIER", "window", "profile", "draft", "lossy", "RAM budget", "expert cache"))
    ][-25:]

    summary = {
        "run_id": run_id,
        "name": name,
        "cfg": cfg,
        "startup": startup_info,
        "warning": mon.warning,
        "results": results,
        "log_highlights": tail_lines,
    }
    with (LOGS / "stq-sweep.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return summary


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    if mode == "baseline":
        # Quick smoke + profiler comparison of MTP vs DFlash2 vs DMTP on STQ 2.0bpw
        configs = [
            ("mtp-int8", {"drafter": "mtp", "spec": 8, "kv": "int8", "reserve": 384, "suffix_draft": 3}),
            ("dflash2-int8", {"drafter": "dflash2", "spec": 8, "kv": "int8", "reserve": 256, "suffix_draft": 3}),
            ("dmtp-int8", {"drafter": "dmtp", "spec": 8, "kv": "int8", "reserve": 256, "suffix_draft": 3}),
            ("nodraft-int8", {"spec": 0, "kv": "int8", "reserve": 384}),
        ]
        for cname, c in configs:
            try:
                run_experiment(cname, c, ["sustain", "code", "struct", "chat", "python", "json", "logic"])
            except Exception as e:
                print(f"  FAILED {cname}: {e}", flush=True)
    elif mode == "push100":
        # Sweep KV nvfp4, route_prior, route_tail_skip, relaxed_drafting
        configs = [
            ("mtp-nvfp4-rp05", {"drafter": "mtp", "spec": 8, "kv": "nvfp4", "reserve": 256, "suffix_draft": 3, "route_prior": 0.5}),
            ("dflash2-nvfp4-rp05", {"drafter": "dflash2", "spec": 8, "kv": "nvfp4", "reserve": 256, "suffix_draft": 3, "route_prior": 0.5}),
            ("dflash2-nvfp4-rp15", {"drafter": "dflash2", "spec": 8, "kv": "nvfp4", "reserve": 256, "suffix_draft": 3, "route_prior": 1.5}),
            ("dflash2-nvfp4-rp25-ts5", {"drafter": "dflash2", "spec": 8, "kv": "nvfp4", "reserve": 256, "suffix_draft": 3, "route_prior": 2.5, "route_tail_skip": 5}),
            ("dflash2-nvfp4-rp40-ts4", {"drafter": "dflash2", "spec": 8, "kv": "nvfp4", "reserve": 256, "suffix_draft": 3, "route_prior": 4.0, "route_tail_skip": 4}),
            ("dflash2-nvfp4-rp60-ts3", {"drafter": "dflash2", "spec": 8, "kv": "nvfp4", "reserve": 256, "suffix_draft": 3, "route_prior": 6.0, "route_tail_skip": 3}),
            ("mtp-nvfp4-rp40-ts4", {"drafter": "mtp", "spec": 8, "kv": "nvfp4", "reserve": 256, "suffix_draft": 3, "route_prior": 4.0, "route_tail_skip": 4}),
        ]
        for cname, c in configs:
            try:
                run_experiment(cname, c, ["sustain", "code", "struct", "chat", "python", "json", "logic"])
            except Exception as e:
                print(f"  FAILED {cname}: {e}", flush=True)
    elif mode == "single":
        cfg_obj = json.loads(sys.argv[2])
        tags = sys.argv[3].split(",") if len(sys.argv) > 3 else ["sustain", "code", "struct", "chat", "python", "json", "logic"]
        temp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
        run_experiment(cfg_obj.pop("name", "custom"), cfg_obj, tags, temperature=temp)
