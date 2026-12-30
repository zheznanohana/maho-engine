#!/usr/bin/env python3
"""Test 3 original-router (__restore__) speed tiers + fix Pelican max_tokens=4096 so SVG completes."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from bench_ablation_tiers import (
    OUT_DIR,
    api,
    chat,
    extract_python_code,
    gpu_temp,
    has_gibberish,
    make_cfg,
    ngram_rep,
    run_py_tests,
    wait_cool,
)

ORIG_TIERS = [
    {
        "tier": "O0",
        "id": "O0_orig_lossless",
        "label": "原始无损 (rp=0, ts=0, rx=0)",
        "cfg": make_cfg("__restore__", "", "profiles/remoe_v3/remoe_v3_code_1240.prof", 0.0, 0, 0.0),
    },
    {
        "tier": "O1",
        "id": "O1_orig_gentle",
        "label": "原始轻提 (rp=2.5, ts=0, rx=0.15)",
        "cfg": make_cfg("__restore__", "", "profiles/remoe_v3/remoe_v3_code_1240.prof", 2.5, 0, 0.15),
    },
    {
        "tier": "O2",
        "id": "O2_orig_sweet",
        "label": "原始甜点 (rp=4.0, ts=1, rx=0.25)",
        "cfg": make_cfg("__restore__", "", "profiles/remoe_v3/remoe_v3_code_1240.prof", 4.0, 1, 0.25),
    },
    {
        "tier": "O3",
        "id": "O3_orig_fast",
        "label": "原始高速 (rp=5.0, ts=1, rx=0.35)",
        "cfg": make_cfg("__restore__", "", "profiles/remoe_v3/remoe_v3_code_1240.prof", 5.0, 1, 0.35),
    },
]


def eval_one(spec: dict) -> dict:
    tid = spec["id"]
    print(f"\n==================== {spec['label']} ====================", flush=True)
    api("/api/engine/restart", {"active_preset": "custom", "engine_cfg": spec["cfg"]}, timeout=15)
    time.sleep(2.5)
    for _ in range(55):
        time.sleep(1.0)
        d = api("/api/telemetry?since=0", timeout=5)
        if d["engine"]["status"] == "running":
            break
    chat("OK", effort="none", max_tokens=8)
    print(f"  Warmed up at GPU {wait_cool(81, 18)}C", flush=True)

    task_metrics = []
    # 1. Math (20)
    math_qs = [
        ("计算 27 * 34 + 128 * 37 等于多少？只给出简洁步骤和最终数字。", lambda a: "5654" in a.replace(",", "")),
        ("池塘里睡莲每天面积翻倍，第30天铺满整个池塘，第几天铺满四分之一？简洁回答。", lambda a: "28" in a),
        ("鸡兔同笼，共35个头、94条腿，鸡和兔各有多少只？简洁回答。", lambda a: ("23" in a) and ("12" in a)),
        ("一辆车去程 60 km/h，原路返回 40 km/h，往返全程平均速度是多少 km/h？简洁回答。", lambda a: "48" in a),
    ]
    math_pts = 0
    for idx, (q, fn) in enumerate(math_qs, 1):
        ans, rsn, _, m = chat(q, effort="low", max_tokens=600)
        ok = fn(ans) and (not has_gibberish(ans)) and (not has_gibberish(rsn))
        if ok:
            math_pts += 5
        task_metrics.append({"task": f"math{idx}", "ok": ok, **m})

    # 2. Python (20)
    code_pts = 0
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
    task_metrics.append({"task": "code2", "ok": p2_ok, **m2})

    # 3. JSON (20)
    j_ans, _, _, mj = chat(
        "从下面文字提取严格 JSON（不要 markdown 以外的多余解释），包含字段 `company`(string), `year`(int), `revenue_billion`(number), `products`(string 数组)：\n"
        "「2025年，星河动力公司公布全年营收达到 18.5 亿元，旗下主力产品包括星舟一号火箭、天枢卫星总线和极光发动机。」",
        effort="none",
        max_tokens=300,
    )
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
            if isinstance(obj.get("products"), list) and len(obj["products"]) >= 3:
                json_pts += 5
    except Exception:
        pass
    if has_gibberish(j_ans):
        json_pts = 0
    task_metrics.append({"task": "json", "ok": json_pts == 20, **mj})

    # 4. Writing (20)
    w_ans, _, w_fin, mw = chat(
        "请用 300 字左右的清晰中文，向程序员科普为什么 35B MoE 大模型在 6GB 显存笔记本上推理时，专家缓存命中率和 PCIe/SSD 带宽比纯 GPU 算力更关键。分三段论述。",
        effort="none",
        max_tokens=700,
    )
    w_rep = ngram_rep(w_ans)
    write_pts = 0
    if not has_gibberish(w_ans):
        if len(w_ans) >= 180:
            write_pts += 6
        if w_fin == "stop":
            write_pts += 6
        if w_rep < 0.05:
            write_pts += 8
        elif w_rep < 0.12:
            write_pts += 4
    task_metrics.append({"task": "zh_write", "ok": write_pts >= 16, "rep": w_rep, **mw})

    # 5. Pelican SVG (20) - concise 800x600 with 4096 token room so it ALWAYS closes </svg>!
    pel_prompt = (
        "请用单个精炼完整的 800x600 SVG 代码（控制在 120 行以内）画一只戴草帽、背邮包的鹈鹕在海边日落公路上骑复古双杠自行车。"
        "包含 <defs> 渐变、4 个分层 <g>（背景夕阳海面、公路、自行车、鹈鹕），车轮落地、翅膀握车把、双脚踩踏板。只输出完整 <svg>...</svg> 代码。"
    )
    s_ans, _, s_fin, ms = chat(pel_prompt, effort="none", max_tokens=4096)
    svg_pts = 0
    xml_ok = False
    elems = groups = 0
    sm = re.search(r"(<svg[\s\S]*?</svg>)", s_ans, re.I)
    if sm and not has_gibberish(s_ans):
        svg_str = sm.group(1)
        (OUT_DIR / f"pelican_{tid}.svg").write_text(svg_str, encoding="utf-8")
        try:
            root = ET.fromstring(svg_str)
            xml_ok = True
            elems = sum(1 for _ in root.iter())
            groups = sum(1 for e in root.iter() if e.tag.split("}")[-1].lower() == "g")
            svg_pts += 8
            if elems >= 25:
                svg_pts += 4
            if groups >= 3:
                svg_pts += 4
            if s_fin == "stop":
                svg_pts += 4
        except Exception:
            pass
    task_metrics.append({"task": "pelican_svg", "ok": xml_ok, "elems": elems, "groups": groups, **ms})

    total = math_pts + code_pts + json_pts + write_pts + svg_pts
    all_tps = [x.get("tps", 0.0) for x in task_metrics if x.get("tps", 0.0) > 0]
    all_hit = [x.get("hit", 0.0) for x in task_metrics if x.get("hit", 0.0) > 0]
    all_ssd = [x.get("ssd", 0.0) for x in task_metrics if "ssd" in x]
    avg_tps = round(sum(all_tps) / max(1, len(all_tps)), 1)
    peak_tps = round(max(all_tps) if all_tps else 0.0, 1)
    avg_hit = round(sum(all_hit) / max(1, len(all_hit)), 1)
    avg_ssd = round(sum(all_ssd) / max(1, len(all_ssd)), 1)
    res = {
        "id": tid,
        "label": spec["label"],
        "cfg": spec["cfg"],
        "score": total,
        "breakdown": {"math": math_pts, "python": code_pts, "json": json_pts, "writing": write_pts, "pelican_svg": svg_pts},
        "avg_tps": avg_tps,
        "peak_tps": peak_tps,
        "pelican_tps": round(ms.get("tps", 0.0), 1),
        "json_tps": round(mj.get("tps", 0.0), 1),
        "avg_hit": avg_hit,
        "avg_ssd": avg_ssd,
        "pelican_xml": xml_ok,
        "pelican_elems": elems,
        "writing_rep": w_rep,
    }
    print(
        f"  ==> {tid}: SCORE={total}/100 ({math_pts}/{code_pts}/{json_pts}/{write_pts}/{svg_pts}) | "
        f"avg={avg_tps} (peak={peak_tps}, pelican={res['pelican_tps']}, json={res['json_tps']}) | "
        f"hit={avg_hit}% ssd={avg_ssd}% | svg_xml={xml_ok}({elems}el)",
        flush=True,
    )
    return res


def main() -> None:
    results = []
    for spec in ORIG_TIERS:
        results.append(eval_one(spec))
        (OUT_DIR / "orig_ablation_results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
