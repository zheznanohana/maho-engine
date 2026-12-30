#!/usr/bin/env python3
"""Standard 28-Question Quality Gate (Gate-28) for TinyVRAM-Turbo / Qwen4-35B-A3B 6GB.

Prevents silent accuracy regressions when tuning routing, quantization, or speculative decoding.
Covers 6 domains (28 deterministic auto-graded items):
  - Math Reasoning (8 GSM8K-style problems)
  - Python Coding (6 unit-tested algorithms executed in real Python)
  - Strict JSON / Schema Extraction (4 items)
  - Logic & Deduction (4 items)
  - Chinese / English Knowledge & Constraints (4 items)
  - Structured SVG & Anti-Repetition (2 items)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ask(url: str, key: str, model: str, prompt: str, effort: str = "low", max_tokens: int = 512) -> tuple[str, str, float, int]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with OPENER.open(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = max(0.05, time.monotonic() - t0)
    ch = data["choices"][0]
    msg = ch["message"]
    ans = msg.get("content") or ""
    fin = ch.get("finish_reason") or ""
    tok = int((data.get("usage") or {}).get("completion_tokens") or max(1, len(ans) // 2))
    return ans, fin, tok / dt, tok


def no_gib(s: str) -> bool:
    c = re.sub(r"<!--[\s\S]*?-->", " ", s or "")
    return not bool(re.search(r"([a-zA-Z0-9])\1{9,}|([a-zA-Z]{2,5})\2{4,}", c))


def run_py(ans: str, asserts: str) -> bool:
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", ans, re.I)
    code = m.group(1).strip() if m else ans.strip()
    try:
        p = subprocess.run([sys.executable, "-c", code + "\n\n" + asserts + "\nprint('OK_PY')\n"], capture_output=True, text=True, timeout=5)
        return p.returncode == 0 and "OK_PY" in p.stdout
    except Exception:
        return False


def check_json(ans: str, fn) -> bool:
    try:
        m = re.search(r"\{[\s\S]*\}", ans)
        return bool(m and fn(json.loads(m.group(0))))
    except Exception:
        return False


def check_svg(ans: str) -> bool:
    m = re.search(r"(<svg[\s\S]*?</svg>)", ans, re.I)
    if not m:
        return False
    try:
        root = ET.fromstring(m.group(1))
        return sum(1 for _ in root.iter()) >= 12
    except Exception:
        return False


def build_cases() -> list[tuple[str, str, str, str, int, object]]:
    # (id, cat, prompt, effort, max_tokens, checker)
    return [
        # --- 8 Math (GSM8K-style) ---
        ("M1", "math", "计算 27 * 34 + 128 * 37 等于多少？只给最终数字。", "low", 400, lambda a, f: "5654" in a.replace(",", "")),
        ("M2", "math", "睡莲每天面积翻倍，第30天铺满池塘，第几天铺满四分之一？简洁回答。", "low", 400, lambda a, f: "28" in a),
        ("M3", "math", "鸡兔同笼共35头、94条腿，鸡和兔各几只？简洁回答。", "low", 400, lambda a, f: "23" in a and "12" in a),
        ("M4", "math", "去程60km/h，原路返回40km/h，往返平均速度是多少km/h？", "low", 400, lambda a, f: "48" in a),
        ("M5", "math", "一件商品先涨价20%，再降价20%，最终价格是原价的百分之多少？", "low", 400, lambda a, f: "96" in a),
        ("M6", "math", "3台机器3分钟造3个零件，100台机器造100个零件需要几分钟？", "low", 400, lambda a, f: "3" in a and "100" not in a.splitlines()[-1]),
        ("M7", "math", "甲单独干活要6天，乙单独要12天，两人合作需要几天完成？", "low", 400, lambda a, f: "4" in a),
        ("M8", "math", "求等差数列 3, 7, 11, ..., 39 的总和。", "low", 400, lambda a, f: "210" in a),
        # --- 6 Python Coding ---
        ("P1", "code", "写 Python 函数 `merge_intervals(intervals)` 合并重叠区间并按起点排序。只给代码块。", "none", 450,
         lambda a, f: run_py(a, "assert merge_intervals([[1,3],[2,6],[8,10]])==[[1,6],[8,10]]\nassert merge_intervals([])==[]")),
        ("P2", "code", "写 Python 函数 `is_valid_brackets(s: str) -> bool` 校验 '()[]{}' 匹配。只给代码块。", "none", 450,
         lambda a, f: run_py(a, "assert is_valid_brackets('([{}])') is True\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('') is True")),
        ("P3", "code", "写 Python 函数 `two_sum(nums, target)` 返回相加等于 target 的两个不同下标列表。只给代码块。", "none", 450,
         lambda a, f: run_py(a, "r=two_sum([2,7,11,15],9); assert sorted(r)==[0,1]\nr2=two_sum([3,2,4],6); assert sorted(r2)==[1,2]")),
        ("P4", "code", "写 Python 函数 `is_prime(n: int) -> bool` 判断质数（n<=1 返回 False）。只给代码块。", "none", 400,
         lambda a, f: run_py(a, "assert is_prime(2) and is_prime(97) and not is_prime(1) and not is_prime(91)")),
        ("P5", "code", "写 Python 函数 `flatten(lst)` 递归拍平任意嵌套列表。只给代码块。", "none", 400,
         lambda a, f: run_py(a, "assert flatten([1,[2,[3,4]],5])==[1,2,3,4,5]\nassert flatten([])==[]")),
        ("P6", "code", "写 Python 函数 `rle_encode(s: str) -> str` 实现游程编码，如 'aaabbc' -> 'a3b2c1'。只给代码块。", "none", 400,
         lambda a, f: run_py(a, "assert rle_encode('aaabbc')=='a3b2c1'\nassert rle_encode('')==''")),
        # --- 4 Strict JSON ---
        ("J1", "json", "提取严格JSON，键为 name(str), age(int), city(str)：「林晨今年29岁，住在杭州。」", "none", 200,
         lambda a, f: check_json(a, lambda o: "林晨" in str(o.get("name")) and int(o.get("age", 0)) == 29 and "杭州" in str(o.get("city")))),
        ("J2", "json", "提取严格JSON，键为 company(str), revenue(float), items(list)：「2025年星河科技营收18.5亿，产品有A、B、C。」", "none", 250,
         lambda a, f: check_json(a, lambda o: abs(float(o.get("revenue", 0)) - 18.5) < 0.01 and len(o.get("items", [])) >= 3)),
        ("J3", "json", "把 URL https://api.example.com:8443/v1/chat 解析为严格JSON，键为 scheme, host, port(int), path。", "none", 200,
         lambda a, f: check_json(a, lambda o: o.get("scheme") == "https" and o.get("host") == "api.example.com" and int(o.get("port", 0)) == 8443)),
        ("J4", "json", "返回严格JSON，键为 ok(bool), count(int), tags(list) 满足 ok=true, count=3, tags包含3个颜色英文词。", "none", 200,
         lambda a, f: check_json(a, lambda o: o.get("ok") is True and int(o.get("count", 0)) == 3 and len(o.get("tags", [])) == 3)),
        # --- 4 Logic ---
        ("L1", "logic", "如果所有A都是B，且有些B是C，那么「一定有些A是C」这句话对还是错？直接回答「对」或「错」并一句解释。", "low", 300,
         lambda a, f: "错" in a or "不一定" in a or "False" in a),
        ("L2", "logic", "甲比乙高，丙比丁矮，乙比丁高。谁最高？只给名字。", "low", 300, lambda a, f: "甲" in a),
        ("L3", "logic", "你正在赛跑，超过了第2名，你现在是第几名？简洁回答。", "low", 300, lambda a, f: "2" in a or "二" in a),
        ("L4", "logic", "如果明天是星期五，那么昨天是星期几？简洁回答。", "low", 300, lambda a, f: "三" in a or "Wednesday" in a),
        # --- 4 Knowledge & Constraint ---
        ("K1", "know", "HTTP 状态码 429 表示什么含义？用一句中文回答。", "none", 200, lambda a, f: any(k in a for k in ("过多", "限流", "频率", "Too Many"))),
        ("K2", "know", "TCP 和 UDP 的两个最核心区别是什么？用不超过80字回答。", "none", 250, lambda a, f: ("连接" in a) and ("可靠" in a)),
        ("K3", "know", "In exactly one English sentence, explain what a cache miss is.", "none", 150, lambda a, f: "cache" in a.lower() and len(a.strip()) < 260),
        ("K4", "know", "列举3个常见的无损图像压缩格式（如PNG等），用逗号分隔。", "none", 150, lambda a, f: "PNG" in a.upper()),
        # --- 2 SVG & Anti-Repetition ---
        ("S1", "svg", "写一个精炼完整的 400x300 SVG（60行以内）画一辆简单自行车（含车架、两轮、车把、车座），只输出完整 <svg>...</svg>。", "none", 1500,
         lambda a, f: check_svg(a) and f == "stop"),
        ("S2", "write", "用约220字清晰中文说明显存带宽与计算算力的区别，分成两段，不要重复绕圈。", "none", 500,
         lambda a, f: len(a) >= 140 and f == "stop" and (1.0 - len(set(a[i:i+12] for i in range(0, max(1, len(a)-12), 4))) / max(1, len(range(0, max(1, len(a)-12), 4)))) < 0.08),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="TinyVRAM-Turbo 28-Question Standard Quality Gate")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--key", default="sk-stq-7d0b8551fbc08a0afc67ef851e56f3aa77b2")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cases = build_cases()
    results = []
    cat_pass: dict[str, list[int]] = {}
    tps_all = []
    passed = 0
    for cid, cat, prompt, effort, max_tok, chk in cases:
        ans, fin, tps, tok = ask(args.url, args.key, args.model, prompt, effort=effort, max_tokens=max_tok)
        ok = bool(no_gib(ans) and chk(ans, fin))
        passed += int(ok)
        tps_all.append(tps)
        cat_pass.setdefault(cat, [0, 0])
        cat_pass[cat][0] += int(ok)
        cat_pass[cat][1] += 1
        results.append({"id": cid, "cat": cat, "ok": ok, "tps": round(tps, 1), "tok": tok, "finish": fin})
        print(f"  [{cid:2s} {cat:5s}] {'PASS' if ok else 'FAIL'} | {tps:5.1f} tok/s ({tok:3d} tok, {fin})", flush=True)

    avg_tps = round(sum(tps_all) / max(1, len(tps_all)), 1)
    summary = {"passed": passed, "total": len(cases), "pct": round(100.0 * passed / len(cases), 1), "avg_tps": avg_tps, "by_cat": cat_pass, "cases": results}
    print(f"\n=== GATE-28 RESULT: {passed}/{len(cases)} ({summary['pct']}%) | avg {avg_tps} tok/s ===", flush=True)
    for k, (p, t) in cat_pass.items():
        print(f"  - {k:6s}: {p}/{t}")
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
