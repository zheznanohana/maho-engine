"""Comprehensive quality + speed validation suite for Qwen4-35B-A3B STQ on RTX 3060 6GB.
Tests: sustain (512 tok Chinese prose), code (Python LRU Cache), struct (12-city JSON),
chat, python, json, math, english, and ctx3k needle-in-haystack retrieval.
Audits: n-gram repetition ratio, JSON city count, Python class/def check, needle match, exact speed & VRAM hit.
"""
import json, re, subprocess, sys
from pathlib import Path
from stq_bench import run_experiment, PROMPTS, LOGS

ROOT = Path(__file__).resolve().parent
ELOG = Path(r"C:\Users\zhez\.cache\basalt\f1d6ef00bc50517d\engine.log")

# Add extra quality prompts to PROMPTS
NEEDLE_FILLER = "南极洲是地球最南端的大陆，常年被厚重的冰盖覆盖，气候极端寒冷干燥，科研站定期开展气象、冰川与生态观测。" * 55
PROMPTS["math"] = ("一个水池有进水管和出水管。单开进水管 6 小时注满，单开出水管 9 小时排空。如果同时打开进水管和出水管，多少小时能注满水池？直接给出简短推理和最终数字。", 120)
PROMPTS["english"] = ("Explain in 3 concise bullet points why Mixture-of-Experts (MoE) models are memory-bandwidth bound during single-user autoregressive decoding.", 160)
PROMPTS["needle"] = (NEEDLE_FILLER + "\n【重要暗号：极地科考站2026年的秘密通行码是 AURORA-7391。】\n" + NEEDLE_FILLER[:1200] + "\n请问上面文本中提到的秘密通行码是什么？只回答通行码本身。", 32)


def patch_router(src: str):
    r = subprocess.run([sys.executable, str(ROOT / "patch_remoe_basalt.py"), src], capture_output=True, text=True, check=True)
    print(r.stdout.strip(), flush=True)


def read_sse_text(run_dir: Path, tag: str) -> str:
    p = run_dir / f"{tag}.sse"
    if not p.exists():
        return ""
    out = []
    for line in p.read_text("utf-8", "replace").splitlines():
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            o = json.loads(line[5:])
            if o.get("choices"):
                out.append(o["choices"][0].get("delta", {}).get("content") or "")
    return "".join(out)


def rep_ratio(txt: str, n: int = 14) -> float:
    clean = re.sub(r"\s+", "", txt)
    if len(clean) < n * 2:
        return 0.0
    grams = [clean[i:i+n] for i in range(len(clean) - n + 1)]
    return round(1.0 - len(set(grams)) / len(grams), 3)


def grade_all(run_dir: Path, results: list[dict]) -> dict:
    by_tag = {r["tag"]: r for r in results}
    audit = {}
    if "sustain" in by_tag:
        t = read_sse_text(run_dir, "sustain")
        rr = rep_ratio(t, 14)
        audit["sustain"] = {"tg": by_tag["sustain"]["tg"], "hit": by_tag["sustain"].get("vram_hit_pct"), "acc": by_tag["sustain"].get("accept_pct"), "rep14": rr, "clean": rr < 0.18 and len(t) > 350}
    if "code" in by_tag:
        t = read_sse_text(run_dir, "code")
        rr = rep_ratio(t, 16)
        ok = ("class " in t and "def " in t and rr < 0.25)
        audit["code"] = {"tg": by_tag["code"]["tg"], "hit": by_tag["code"].get("vram_hit_pct"), "acc": by_tag["code"].get("accept_pct"), "rep16": rr, "clean": ok}
    if "struct" in by_tag:
        t = read_sse_text(run_dir, "struct")
        rr = rep_ratio(t, 14)
        cities = re.findall(r'"city"\s*:\s*"([^"]+)"', t)
        uniq = len(set(cities))
        audit["struct"] = {"tg": by_tag["struct"]["tg"], "hit": by_tag["struct"].get("vram_hit_pct"), "acc": by_tag["struct"].get("accept_pct"), "cities": uniq, "rep14": rr, "clean": uniq >= 4 and rr < 0.25}
    for k in ("chat", "python", "json"):
        if k in by_tag:
            audit[k] = {"tg": by_tag[k]["tg"], "pass": by_tag[k].get("pass")}
    if "math" in by_tag:
        t = read_sse_text(run_dir, "math")
        audit["math"] = {"tg": by_tag["math"]["tg"], "pass": "18" in t, "preview": t[:100].replace("\n", " ")}
    if "english" in by_tag:
        t = read_sse_text(run_dir, "english")
        rr = rep_ratio(t, 16)
        audit["english"] = {"tg": by_tag["english"]["tg"], "clean": rr < 0.15 and len(t) > 80}
    if "needle" in by_tag:
        t = read_sse_text(run_dir, "needle")
        audit["needle"] = {"tg": by_tag["needle"]["tg"], "ttft": by_tag["needle"]["ttft"], "pass": "AURORA-7391" in t, "out": t.strip()[:60]}
    return audit


def run_suite(name: str, cfg: dict, tags=None, temp: float = 0.6):
    tags = tags or ["sustain", "code", "struct", "chat", "python", "json", "math", "english", "needle"]
    epos = ELOG.stat().st_size if ELOG.exists() else 0
    rec = run_experiment(name, cfg, tags, temperature=temp)
    run_dir = LOGS / rec["run_id"]
    aud = grade_all(run_dir, rec["results"])
    print(f"=== AUDIT [{name}] ===", flush=True)
    for k, v in aud.items():
        print(f"  {k:8s}: {v}", flush=True)
    (run_dir / "audit.json").write_text(json.dumps(aud, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec, aud
