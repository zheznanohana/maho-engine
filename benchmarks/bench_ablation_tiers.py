#!/usr/bin/env python3
"""Comprehensive 6-Tier Quality<->Speed Ablation Benchmark (100-pt Objective Suite).

Evaluates 6 discrete tiers (Tier 0: 100% Lossless -> Tier 5: Ultra Turbo) across 5 domains:
  1. Math Reasoning (20 pts): 4 exact-answer questions (CoT low)
  2. Python Coding (20 pts): 2 functions executed against real unit tests
  3. JSON Extraction (20 pts): strict JSON parse + 4 field accuracy checks
  4. Long Chinese Writing (20 pts): >=220 chars, clean finish, zero gibberish, low n-gram rep
  5. Pelican-on-Bicycle SVG (20 pts): valid XML parse, >=20 elems, >=3 <g> layers, zero gibberish

Measures exact decode speed (tok/s), VRAM hit %, SSD miss %, acceptance %, and % retention vs Tier 0.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PANEL = "http://127.0.0.1:8000"
KEY = "sk-stq-7d0b8551fbc08a0afc67ef851e56f3aa77b2"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
OUT_DIR = Path("E:/newmodel/ablation_tiers")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_cfg(
    router: str = "__restore__",
    lora: str = "",
    placement: str = "profiles/remoe_v3/remoe_v3_all_1240.prof",
    route_prior: float = 0.0,
    route_tail_skip: int = 0,
    relaxed_drafting: float = 0.0,
) -> dict:
    return {
        "router": router,
        "lora": lora,
        "placement": placement,
        "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
        "drafter": "dflash2",
        "spec": 8,
        "route_prior": route_prior,
        "route_tail_skip": route_tail_skip,
        "relaxed_drafting": relaxed_drafting,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "expert_cache": "auto",
        "vram_reserve_mib": 320,
        "ram_reserve_mib": 768,
        "resident_budget_gib": "1",
        "pool_workers": 7,
        "max_context": 131072,
        "kv": "nvfp4",
        "adapt_every": "1",
        "adapt_swaps": "32",
    }


TIERS = [
    {
        "tier": 0,
        "id": "T0_lossless",
        "label": "档位 0 · 原版无损（精致缓慢）",
        "short": "原版无损",
        "cfg": make_cfg("__restore__", "", "profiles/remoe_v3/remoe_v3_all_1240.prof", 0.0, 0, 0.0),
    },
    {
        "tier": 1,
        "id": "T1_refined",
        "label": "档位 1 · 精致微提（几乎无损）",
        "short": "精致微提",
        "cfg": make_cfg("profiles/remoe_v3/remoe_v3_blend_a15.safetensors", "", "profiles/remoe_v3/remoe_v3_all_1240.prof", 3.5, 1, 0.15),
    },
    {
        "tier": 2,
        "id": "T2_balanced",
        "label": "档位 2 · 稳态甜点（均衡推荐）",
        "short": "稳态甜点",
        "cfg": make_cfg("profiles/remoe_v3/remoe_v3_blend_a15.safetensors", "", "profiles/remoe_v3/remoe_v3_all_1240.prof", 4.8, 1, 0.30),
    },
    {
        "tier": 3,
        "id": "T3_snappy",
        "label": "档位 3 · 高效畅快（轻度激进）",
        "short": "高效畅快",
        "cfg": make_cfg("profiles/remoe_v3/remoe_v3_blend_a15.safetensors", "", "profiles/remoe_v3/remoe_v3_code_1240.prof", 5.5, 1, 0.35),
    },
    {
        "tier": 4,
        "id": "T4_sprint_lora",
        "label": "档位 4 · 高速冲刺（LoRA 兜底）",
        "short": "高速冲刺",
        "cfg": make_cfg(
            "profiles/remoe/remoe_blend_a25.safetensors",
            "profiles/remoe_v3/lora_s100/adapter_model.safetensors",
            "profiles/remoe_v3/remoe_v3_all_1240.prof",
            6.5,
            2,
            0.40,
        ),
    },
    {
        "tier": 5,
        "id": "T5_ultra_turbo",
        "label": "档位 5 · 极限狂飙（潦草极速）",
        "short": "极限狂飙",
        "cfg": make_cfg(
            "profiles/remoe_v3/remoe_v3_blend_a20.safetensors",
            "profiles/remoe_v3/lora_s100/adapter_model.safetensors",
            "profiles/remoe_v3/remoe_v3_all_1240.prof",
            5.5,
            2,
            0.45,
        ),
    },
]


def api(path: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        PANEL + path,
        data=data,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    with OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def gpu_temp() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True
        ).strip()
        return int(out)
    except Exception:
        return -1


def wait_cool(target: int = 81, max_s: int = 20) -> int:
    t0 = time.time()
    while gpu_temp() > target and (time.time() - t0) < max_s:
        time.sleep(2.5)
    return gpu_temp()


def latest_done_metrics() -> dict:
    d = api("/api/telemetry?since=0", timeout=5)
    for item in reversed(d.get("logs", [])):
        msg = item.get("msg", "")
        if " done " in msg and "tg=" in msg:
            out = {"raw": msg, "temp": d["telemetry"].get("temp"), "vfree": d["telemetry"].get("vfree")}
            for pat, key in [
                (r"tg=(\d+)\s+([\d.]+)t/s", "tg_tps"),
                (r"acc=(\d+)%", "acc"),
                (r"dl=([\d.]+)", "dl"),
                (r"hit=([\d.]+)%", "hit"),
                (r"ssd=([\d.]+)%", "ssd"),
            ]:
                mm = re.search(pat, msg)
                if mm:
                    if key == "tg_tps":
                        out["tg"] = int(mm.group(1))
                        out["tps"] = float(mm.group(2))
                    else:
                        out[key] = float(mm.group(1))
            return out
    return {}


def has_gibberish(txt: str) -> bool:
    if not txt:
        return False
    cleaned = re.sub(r"<!--[\s\S]*?-->", " ", txt)
    if re.search(r"([a-zA-Z0-9])\1{9,}", cleaned):
        return True
    if re.search(r"([a-zA-Z]{2,5})\1{4,}", cleaned):
        return True
    return False


def ngram_rep(txt: str, n: int = 12, step: int = 4) -> float:
    if len(txt) < 80:
        return 0.0
    grams = [txt[i : i + n] for i in range(0, len(txt) - n, step)]
    return round(1.0 - len(set(grams)) / max(1, len(grams)), 3)


def chat(prompt: str, effort: str = "none", max_tokens: int = 768) -> tuple[str, str, str, dict]:
    resp = api(
        "/v1/chat/completions",
        {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": effort,
            "max_tokens": max_tokens,
        },
        timeout=210,
    )
    ch = resp["choices"][0]
    msg = ch["message"]
    m = latest_done_metrics()
    return (msg.get("content") or ""), (msg.get("reasoning_content") or ""), (ch.get("finish_reason") or ""), m


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", text, re.I)
    return m.group(1).strip() if m else text.strip()


def run_py_tests(code: str, test_code: str) -> bool:
    script = code + "\n\n" + test_code + "\nprint('PASS_ALL')\n"
    try:
        p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5)
        return p.returncode == 0 and "PASS_ALL" in p.stdout
    except Exception:
        return False


def eval_tier(tier_spec: dict) -> dict:
    tid = tier_spec["id"]
    print(f"\n==================== {tier_spec['label']} ====================", flush=True)
    api("/api/engine/restart", {"active_preset": "custom", "engine_cfg": tier_spec["cfg"]}, timeout=15)
    time.sleep(2.5)
    ready = False
    for _ in range(55):
        time.sleep(1.0)
        d = api("/api/telemetry?since=0", timeout=5)
        st = d["engine"]["status"]
        if st == "running":
            ready = True
            break
        if st == "error":
            print("  START ERROR:", d["engine"].get("last_error"), flush=True)
            return {"id": tid, "tier": tier_spec["tier"], "error": d["engine"].get("last_error")}
    if not ready:
        return {"id": tid, "tier": tier_spec["tier"], "error": "timeout"}

    # Warmup
    chat("OK", effort="none", max_tokens=8)
    cool_t = wait_cool(81, 18)
    print(f"  Warmed up, starting suite at GPU {cool_t}C", flush=True)

    task_metrics: list[dict] = []

    # --- 1. MATH (20 pts: 4 questions x 5 pts, CoT low) ---
    math_qs = [
        ("计算 27 * 34 + 128 * 37 等于多少？只给出简洁步骤和最终数字。", lambda a: "5654" in a.replace(",", "")),
        ("池塘里睡莲每天面积翻倍，第30天铺满整个池塘，第几天铺满四分之一？简洁回答。", lambda a: "28" in a),
        ("鸡兔同笼，共35个头、94条腿，鸡和兔各有多少只？简洁回答。", lambda a: ("23" in a) and ("12" in a)),
        ("一辆车去程 60 km/h，原路返回 40 km/h，往返全程平均速度是多少 km/h？简洁回答。", lambda a: "48" in a),
    ]
    math_pts = 0
    math_tps_list = []
    for idx, (q, check_fn) in enumerate(math_qs, 1):
        ans, rsn, fin, m = chat(q, effort="low", max_tokens=600)
        ok = check_fn(ans) and (not has_gibberish(ans)) and (not has_gibberish(rsn))
        if ok:
            math_pts += 5
        math_tps_list.append(m.get("tps", 0.0))
        task_metrics.append({"task": f"math{idx}", "ok": ok, **m})
    math_avg_tps = round(sum(math_tps_list) / max(1, len(math_tps_list)), 1)
    print(f"  [1/5 Math]    {math_pts:2d}/20 pts | avg {math_avg_tps:5.1f} tok/s", flush=True)

    # --- 2. PYTHON CODING (20 pts: 2 real unit-tested functions x 10 pts) ---
    code_pts = 0
    code_tps_list = []
    p1_ans, _, _, m1 = chat(
        "用 Python 写一个函数 `merge_intervals(intervals)` 合并所有重叠区间，输入为 `list[list[int]]`，返回按起点排序后的合并结果。只输出 Python 代码块。",
        effort="none",
        max_tokens=512,
    )
    p1_ok = (not has_gibberish(p1_ans)) and run_py_tests(
        extract_python_code(p1_ans),
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
        "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
        "assert merge_intervals([]) == []\n"
        "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n",
    )
    if p1_ok:
        code_pts += 10
    code_tps_list.append(m1.get("tps", 0.0))
    task_metrics.append({"task": "code1", "ok": p1_ok, **m1})

    p2_ans, _, _, m2 = chat(
        "用 Python 写一个函数 `is_valid_brackets(s: str) -> bool` 判断只包含 '()[]{}' 的字符串括号是否合法闭合。只输出 Python 代码块。",
        effort="none",
        max_tokens=512,
    )
    p2_ok = (not has_gibberish(p2_ans)) and run_py_tests(
        extract_python_code(p2_ans),
        "assert is_valid_brackets('()[]{}') is True\n"
        "assert is_valid_brackets('([{}])') is True\n"
        "assert is_valid_brackets('(]') is False\n"
        "assert is_valid_brackets('([)]') is False\n"
        "assert is_valid_brackets('') is True\n"
        "assert is_valid_brackets('(') is False\n",
    )
    if p2_ok:
        code_pts += 10
    code_tps_list.append(m2.get("tps", 0.0))
    task_metrics.append({"task": "code2", "ok": p2_ok, **m2})
    code_avg_tps = round(sum(code_tps_list) / 2, 1)
    print(f"  [2/5 Python]  {code_pts:2d}/20 pts | avg {code_avg_tps:5.1f} tok/s (p1={p1_ok}, p2={p2_ok})", flush=True)

    # --- 3. JSON EXTRACTION (20 pts) ---
    j_prompt = (
        "从下面文字提取严格 JSON（不要 markdown 以外的多余解释），包含字段 "
        "`company`(string), `year`(int), `revenue_billion`(number), `products`(string 数组)：\n"
        "「2025年，星河动力公司公布全年营收达到 18.5 亿元，旗下主力产品包括星舟一号火箭、天枢卫星总线和极光发动机。」"
    )
    j_ans, _, _, mj = chat(j_prompt, effort="none", max_tokens=300)
    json_pts = 0
    try:
        jm = re.search(r"\{[\s\S]*\}", j_ans)
        obj = json.loads(jm.group(0)) if jm else {}
        if isinstance(obj, dict):
            if "星河动力" in str(obj.get("company", "")):
                json_pts += 5
            if int(obj.get("year", 0)) == 2025:
                json_pts += 5
            if abs(float(obj.get("revenue_billion", 0)) - 18.5) < 0.01:
                json_pts += 5
            prods = obj.get("products", [])
            if isinstance(prods, list) and len(prods) >= 3:
                json_pts += 5
    except Exception:
        pass
    if has_gibberish(j_ans):
        json_pts = 0
    task_metrics.append({"task": "json", "ok": json_pts == 20, **mj})
    print(f"  [3/5 JSON]    {json_pts:2d}/20 pts | {mj.get('tps', 0.0):5.1f} tok/s", flush=True)

    # --- 4. LONG CHINESE WRITING + ANTI-REPETITION (20 pts) ---
    w_ans, _, w_fin, mw = chat(
        "请用 300 字左右的清晰中文，向程序员科普为什么 35B MoE 大模型在 6GB 显存笔记本上推理时，专家缓存命中率和 PCIe/SSD 带宽比纯 GPU 算力更关键。分三段论述。",
        effort="none",
        max_tokens=700,
    )
    w_rep = ngram_rep(w_ans)
    w_gib = has_gibberish(w_ans)
    write_pts = 0
    if not w_gib:
        if len(w_ans) >= 180:
            write_pts += 6
        if w_fin == "stop":
            write_pts += 6
        if w_rep < 0.05:
            write_pts += 8
        elif w_rep < 0.12:
            write_pts += 4
    task_metrics.append({"task": "zh_write", "ok": write_pts >= 16, "rep": w_rep, **mw})
    print(f"  [4/5 Writing] {write_pts:2d}/20 pts | {mw.get('tps', 0.0):5.1f} tok/s (len={len(w_ans)}, rep={w_rep}, fin={w_fin})", flush=True)

    # --- 5. PELICAN ON BICYCLE SVG (20 pts) ---
    pel_prompt = (
        "请用单个完整的 800x600 SVG 代码画一只戴着草帽、背着邮包的鹈鹕在海边日落公路上骑复古双杠自行车。"
        "要求包含 <defs> 渐变、分层 <g> 结构（背景、公路、自行车、鹈鹕）、车轮落地、翅膀握车把、双脚踩踏板。"
        "保持代码精炼完整，直接输出可直接渲染的完整 <svg>...</svg> 代码。"
    )
    s_ans, _, s_fin, ms = chat(pel_prompt, effort="none", max_tokens=2800)
    svg_pts = 0
    xml_ok = False
    elems = groups = 0
    s_gib = has_gibberish(s_ans)
    sm = re.search(r"(<svg[\s\S]*?</svg>)", s_ans, re.I)
    if sm and not s_gib:
        svg_str = sm.group(1)
        (OUT_DIR / f"pelican_{tid}.svg").write_text(svg_str, encoding="utf-8")
        try:
            root = ET.fromstring(svg_str)
            xml_ok = True
            elems = sum(1 for _ in root.iter())
            groups = sum(1 for e in root.iter() if e.tag.split("}")[-1].lower() == "g")
            svg_pts += 8  # valid XML
            if elems >= 25:
                svg_pts += 4
            if groups >= 3:
                svg_pts += 4
            if s_fin == "stop":
                svg_pts += 4
        except Exception:
            pass
    task_metrics.append({"task": "pelican_svg", "ok": xml_ok and not s_gib, "elems": elems, "groups": groups, **ms})
    print(
        f"  [5/5 Pelican] {svg_pts:2d}/20 pts | {ms.get('tps', 0.0):5.1f} tok/s "
        f"(xml={xml_ok}, elems={elems}, groups={groups}, fin={s_fin}, hit={ms.get('hit',0)}%)",
        flush=True,
    )

    total_score = math_pts + code_pts + json_pts + write_pts + svg_pts
    all_tps = [x.get("tps", 0.0) for x in task_metrics if x.get("tps", 0.0) > 0]
    all_hit = [x.get("hit", 0.0) for x in task_metrics if x.get("hit", 0.0) > 0]
    all_ssd = [x.get("ssd", 0.0) for x in task_metrics if "ssd" in x]
    avg_tps = round(sum(all_tps) / max(1, len(all_tps)), 1)
    peak_tps = round(max(all_tps) if all_tps else 0.0, 1)
    avg_hit = round(sum(all_hit) / max(1, len(all_hit)), 1)
    avg_ssd = round(sum(all_ssd) / max(1, len(all_ssd)), 1)

    res = {
        "tier": tier_spec["tier"],
        "id": tid,
        "label": tier_spec["label"],
        "short": tier_spec["short"],
        "cfg": tier_spec["cfg"],
        "score": total_score,
        "breakdown": {
            "math": math_pts,
            "python": code_pts,
            "json": json_pts,
            "writing": write_pts,
            "pelican_svg": svg_pts,
        },
        "avg_tps": avg_tps,
        "peak_tps": peak_tps,
        "pelican_tps": round(ms.get("tps", 0.0), 1),
        "json_tps": round(mj.get("tps", 0.0), 1),
        "code_tps": code_avg_tps,
        "math_tps": math_avg_tps,
        "avg_hit": avg_hit,
        "avg_ssd": avg_ssd,
        "pelican_xml": xml_ok,
        "pelican_elems": elems,
        "writing_rep": w_rep,
        "temp_end": gpu_temp(),
    }
    print(
        f"  ==> SUMMARY {tid}: SCORE={total_score}/100 | avg={avg_tps} tok/s (peak={peak_tps}, pelican={res['pelican_tps']}, json={res['json_tps']}) | hit={avg_hit}% ssd={avg_ssd}%",
        flush=True,
    )
    return res


def main() -> None:
    results = []
    for spec in TIERS:
        results.append(eval_tier(spec))
        (OUT_DIR / "ablation_results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    base_score = results[0].get("score", 100) or 100
    base_tps = results[0].get("avg_tps", 1.0) or 1.0
    print("\n======================== FINAL 6-TIER ABLATION TABLE ========================")
    print(
        f"{'Tier':16s} | {'Score':7s} | {'vs Orig':7s} | {'Avg t/s':7s} | {'Speedup':7s} | "
        f"{'Pelican':7s} | {'JSON':6s} | {'Hit%':6s} | {'Math/Py/JS/Wr/SVG'}"
    )
    print("-" * 105)
    for r in results:
        if "error" in r:
            print(f"{r['id']:16s} | ERROR: {r['error']}")
            continue
        ret = round(100.0 * r["score"] / base_score, 1)
        spd = round(r["avg_tps"] / base_tps, 2)
        b = r["breakdown"]
        print(
            f"{r['id']:16s} | {r['score']:3d}/100 | {ret:6.1f}% | {r['avg_tps']:7.1f} | {spd:6.2f}x | "
            f"{r['pelican_tps']:7.1f} | {r['json_tps']:6.1f} | {r['avg_hit']:5.1f}% | "
            f"{b['math']:2d}/{b['python']:2d}/{b['json']:2d}/{b['writing']:2d}/{b['pelican_svg']:2d}"
        )


if __name__ == "__main__":
    main()
