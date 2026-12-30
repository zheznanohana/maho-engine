#!/usr/bin/env python3
"""Qwen4-35B-A3B STQ Basalt Local Control Panel + OpenAI/Anthropic API Gateway.

Zero-dependency Python 3.10+ stdlib server providing:
  - OpenAI & Anthropic compatible reverse proxy with true real-time SSE chunked streaming
  - API key management & Bearer / x-api-key authentication
  - Smart request injection (disable thinking, default temperature, model alias)
  - Basalt engine lifecycle control, Windows Job Object supervision, and automatic ReMoE router patching
  - Live NVML GPU + RAM telemetry and scrollable engine/panel logs
"""

from __future__ import annotations

import argparse
import atexit
from collections import deque
import ctypes
from datetime import datetime
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Any
from urllib.parse import parse_qs, urlparse

PANEL_DIR = Path(__file__).resolve().parent
ROOT_DIR = PANEL_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CONFIG_PATH = PANEL_DIR / "config.json"
INDEX_PATH = PANEL_DIR / "index.html"
PATCH_SCRIPT = ROOT_DIR / "patch_remoe_basalt.py"
DEFAULT_PACK = ROOT_DIR / "models" / "Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt"
PROFILES_DIR = ROOT_DIR / "profiles"

# Optional imports from parent repo (read-only telemetry + Windows Job Object helper)
try:
    import monitor as _monitor_mod
except Exception:
    _monitor_mod = None

try:
    from serve import job_for as _serve_job_for
except Exception:
    _serve_job_for = None


def _fallback_job_for(proc: subprocess.Popen) -> Any:
    k = ctypes.windll.kernel32
    k.CreateJobObjectW.restype = ctypes.c_void_p
    j = ctypes.c_void_p(k.CreateJobObjectW(None, None))
    buf = ctypes.create_string_buffer(144)
    ctypes.c_uint.from_buffer(buf, 16).value = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (
        not j
        or not k.SetInformationJobObject(j, 9, buf, len(buf))
        or not k.AssignProcessToJobObject(j, ctypes.c_void_p(int(proc._handle)))
    ):
        if j:
            k.CloseHandle(j)
        raise OSError("cannot supervise server job")
    return j


def create_job_for(proc: subprocess.Popen) -> Any:
    fn = _serve_job_for or _fallback_job_for
    return fn(proc)


def close_job_handle(job: Any) -> None:
    if not job:
        return
    try:
        ctypes.windll.kernel32.CloseHandle(job)
    except Exception:
        pass


def find_basalt_paths() -> tuple[Path | None, Path | None]:
    matches = sorted((ROOT_DIR / "engine" / "basalt").glob("*/bin/basalt.exe"))
    if not matches:
        return None, None
    binary = matches[0]
    py_exe = binary.parent.parent / ".venv" / "Scripts" / "python.exe"
    return binary, py_exe


QUALITY_SPEED_TIERS: list[dict[str, Any]] = [
    {
        "tier": 0,
        "id": "tier_0_lossless",
        "name": "档位 0 · 原版无损（精致缓慢）",
        "short": "原版无损",
        "badge": "100% 原版满血",
        "avg_tps": "22.4 tok/s",
        "peak_tps": "27.4 tok/s",
        "speedup": "1.00×",
        "retention": "100.0% (100/100)",
        "breakdown": "数学 20/20 · Python 20/20 · JSON 20/20 · 写作 20/20 · 鹈鹕SVG 20/20",
        "desc": "100% 原始 BF16 路由器 + 零路由偏置 + 零丢专家 + 无损 DFlash2 校验。复杂算法、严谨数学与生产代码零损失基准。",
        "engine_cfg": {
            "router": "__restore__",
            "lora": "",
            "placement": "profiles/remoe_v3/remoe_v3_code_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 0.0,
            "route_tail_skip": 0,
            "relaxed_drafting": 0.0,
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
        },
    },
    {
        "tier": 1,
        "id": "tier_1_refined",
        "name": "档位 1 · 精致微提（近乎无损）",
        "short": "精致微提",
        "badge": "95% 精度 · 零丢专家",
        "avg_tps": "21–27 tok/s",
        "peak_tps": "32 tok/s",
        "speedup": "1.1×",
        "retention": "95.0% (95/100)",
        "breakdown": "数学 20/20 · Python 20/20 · JSON 15/20 · 写作 20/20 · 鹈鹕SVG 20/20",
        "desc": "保持原始路由与零丢专家（tail_skip=0），仅开启极轻度 route_prior=2.5 与 relaxed=0.15，几乎不损编程与推理精度。",
        "engine_cfg": {
            "router": "__restore__",
            "lora": "",
            "placement": "profiles/remoe_v3/remoe_v3_code_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 2.5,
            "route_tail_skip": 0,
            "relaxed_drafting": 0.15,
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
        },
    },
    {
        "tier": 2,
        "id": "tier_2_steady_cot",
        "name": "档位 2 · 稳态长 CoT（无损草稿校验）",
        "short": "稳态长CoT",
        "badge": "长思考防漂移",
        "avg_tps": "44–55 tok/s",
        "peak_tps": "62 tok/s",
        "speedup": "2.2×",
        "retention": "~90%",
        "breakdown": "无损草稿校验 (relaxed=0) · 85% 显存命中 · 长 CoT 零复读",
        "desc": "关闭 relaxed_drafting（0.0 严格校验），只用原始路由 + rp=4.8 + ts=1 提速 2 倍以上，适合超长多轮 CoT 对话。",
        "engine_cfg": {
            "router": "__restore__",
            "lora": "",
            "placement": "profiles/remoe_v3/remoe_v3_code_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 4.8,
            "route_tail_skip": 1,
            "relaxed_drafting": 0.0,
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
        },
    },
    {
        "tier": 3,
        "id": "tier_3_sweet_spot",
        "name": "档位 3 · 黄金甜点（日常主力推荐 ⭐）",
        "short": "黄金甜点⭐",
        "badge": "3.20× 提速 · 85% 保留",
        "avg_tps": "71.6 tok/s",
        "peak_tps": "101.3 tok/s",
        "speedup": "3.20×",
        "retention": "85.0% (85/100)",
        "breakdown": "数学 20/20 · Python 10/20 · JSON 15/20 · 写作 20/20 · 鹈鹕SVG 20/20",
        "desc": "10 组实测综合冠军！原始 BF16 路由（无需 Patch 秒切）+ code_1240.prof + rp=5.0/ts=1/rx=0.35，均速破 71、峰值破百，数学/写作/鹈鹕全满分。",
        "engine_cfg": {
            "router": "__restore__",
            "lora": "",
            "placement": "profiles/remoe_v3/remoe_v3_code_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 5.0,
            "route_tail_skip": 1,
            "relaxed_drafting": 0.35,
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
        },
    },
    {
        "tier": 4,
        "id": "tier_4_remoe_fast",
        "name": "档位 4 · ReMoE 高命中（JSON / 写作飞驰）",
        "short": "ReMoE高命中",
        "badge": "87–97% 命中 · 极低读盘",
        "avg_tps": "64.7 tok/s",
        "peak_tps": "97.9 tok/s",
        "speedup": "3.00×",
        "retention": "87.5% (非SVG四项 70/80)",
        "breakdown": "数学 20/20 · Python 10/20 · JSON 20/20 (74.3t/s) · 写作 20/20",
        "desc": "启用 Colab Stage 3C ReMoE v3 a15 蒸馏路由器 + code_1240.prof，显存命中最高 97.3%、SSD 读盘最低 1.6%，JSON 与长写作极快。",
        "engine_cfg": {
            "router": "profiles/remoe_v3/remoe_v3_blend_a15.safetensors",
            "lora": "",
            "placement": "profiles/remoe_v3/remoe_v3_code_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 5.5,
            "route_tail_skip": 1,
            "relaxed_drafting": 0.35,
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
        },
    },
    {
        "tier": 5,
        "id": "tier_5_ultra_draft",
        "name": "档位 5 · 极限狂飙（潦草极速 / 破百草图）",
        "short": "极限狂飙",
        "badge": "峰值 104 tok/s · 潦草草稿",
        "avg_tps": "60–104 tok/s",
        "peak_tps": "104.3 tok/s",
        "speedup": "3.0–4.6×",
        "retention": "62.5% (50/80)",
        "breakdown": "数学 10/20 · Python 0/20 · JSON 20/20 · 写作 20/20",
        "desc": "ReMoE v3 a20 + 14k D+C LoRA + tail_skip=2 + relaxed=0.45。速度最狂暴（短文本 JSON 破 104 tok/s），但复杂代码与精密数学会变潦草。",
        "engine_cfg": {
            "router": "profiles/remoe_v3/remoe_v3_blend_a20.safetensors",
            "lora": "profiles/remoe_v3/lora_s100/adapter_model.safetensors",
            "placement": "profiles/remoe_v3/remoe_v3_all_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 5.5,
            "route_tail_skip": 2,
            "relaxed_drafting": 0.45,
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
        },
    },
]

PRESETS: dict[str, dict[str, Any]] = {
    "voltron_turbo": {
        "name": "Voltron Turbo (破百极速 · 104 tok/s)",
        "badge": "破百极速",
        "desc": "Stage 3B 中文 DFlash2 + ReMoE v3 a20 + 14k D+C LoRA + 1380 槽 + 8核 AVX-512（JSON 104.3 / 代码 64.0 / 数学 65.4 tok/s）。",
        "engine_cfg": {
            "router": "profiles/remoe_v3/remoe_v3_blend_a20.safetensors",
            "lora": "profiles/remoe_v3/lora_s100/adapter_model.safetensors",
            "placement": "profiles/remoe_v3/remoe_v3_all_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 5.5,
            "route_tail_skip": 2,
            "relaxed_drafting": 0.45,
            "expert_cache": "auto",
            "vram_reserve_mib": 384,
            "ram_reserve_mib": 768,
            "resident_budget_gib": "1",
            "pool_workers": 7,
            "max_context": 4096,
            "kv": "int8",
            "adapt_every": "1",
            "adapt_swaps": "32",
        },
        "injection": {
            "default_temperature": 0.6,
            "force_disable_thinking": True,
        },
    },
    "fast_balanced": {
        "name": "Fast Balanced (8/8 无暇冠军)",
        "badge": "稳态推荐",
        "desc": "Stage 3B 中文 DFlash2 + blend25 + 14k D+C LoRA + 1380 槽（长中文 55.5 / 代码 54.2 / JSON 67.3 tok/s，8/8 零复读）。",
        "engine_cfg": {
            "router": "profiles/remoe/remoe_blend_a25.safetensors",
            "lora": "profiles/remoe_v3/lora_s100/adapter_model.safetensors",
            "placement": "profiles/remoe_v3/remoe_v3_all_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 7.5,
            "route_tail_skip": 2,
            "relaxed_drafting": 0.45,
            "expert_cache": "auto",
            "vram_reserve_mib": 384,
            "ram_reserve_mib": 768,
            "resident_budget_gib": "1",
            "pool_workers": 7,
            "max_context": 4096,
            "kv": "int8",
            "adapt_every": "1",
            "adapt_swaps": "32",
        },
        "injection": {
            "default_temperature": 0.6,
            "force_disable_thinking": True,
        },
    },
    "coding_dedicated": {
        "name": "dsh Agent 128K (长上下文推荐)",
        "badge": "dsh 128K",
        "desc": "专为 dsh 优化：128K 上下文 + NVFP4 KV + 显存常驻 20K/其余放内存（仅占 140 MiB 显存）+ 自动满槽 + 代码专家画像 + 14k D+C LoRA。",
        "engine_cfg": {
            "router": "profiles/remoe/remoe_blend_a25.safetensors",
            "lora": "profiles/remoe_v3/lora_s100/adapter_model.safetensors",
            "placement": "profiles/remoe_v3/remoe_v3_code_1240.prof",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 7.5,
            "route_tail_skip": 2,
            "relaxed_drafting": 0.45,
            "expert_cache": "auto",
            "vram_reserve_mib": 384,
            "ram_reserve_mib": 768,
            "resident_budget_gib": "1",
            "pool_workers": 7,
            "max_context": 131072,
            "kv": "nvfp4",
            "presence_penalty": 0.6,
            "repetition_penalty": 1.06,
            "adapt_every": "1",
            "adapt_swaps": "32",
        },
        "injection": {
            "default_temperature": 0.6,
            "force_disable_thinking": True,
        },
    },
    "lossless": {
        "name": "100% Lossless (完全无损)",
        "badge": "原始无损",
        "desc": "自动还原原始 BF16 路由器（--restore），关闭有损路由偏置与宽松草稿，8K 上下文原汁原味输出。",
        "engine_cfg": {
            "router": "__restore__",
            "lora": "",
            "placement": "",
            "draft_vocab": "profiles/draft_vocab_zh_en_16k.bin",
            "drafter": "dflash2",
            "spec": 8,
            "route_prior": 0,
            "route_tail_skip": 0,
            "relaxed_drafting": 0,
            "expert_cache": "auto",
            "vram_reserve_mib": 384,
            "ram_reserve_mib": 1536,
            "resident_budget_gib": "",
            "pool_workers": 7,
            "max_context": 8192,
            "kv": "int8",
            "adapt_every": "",
            "adapt_swaps": "",
        },
        "injection": {
            "default_temperature": 0.6,
            "force_disable_thinking": True,
        },
    },
}


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def generate_api_key() -> str:
    return "sk-stq-" + secrets.token_hex(18)


def default_config() -> dict[str, Any]:
    preset = PRESETS["voltron_turbo"]
    return {
        "gateway": {
            "host": "127.0.0.1",
            "port": 8000,
            "backend_host": "127.0.0.1",
            "backend_port": 18080,
            "require_api_key": True,
            "allow_external_backend": False,
        },
        "injection": {
            "model_alias": "Qwen4-35B-A3B",
            "force_disable_thinking": True,
            "default_temperature": 0.6,
            "rewrite_model_alias": True,
            "strip_system_prompt": True,
            "strip_tools": False,
        },
        "active_preset": "voltron_turbo",
        "last_applied_router": None,
        "engine_cfg": dict(preset["engine_cfg"]),
        "api_keys": [
            {
                "id": secrets.token_hex(6),
                "name": "default-dsh",
                "key": generate_api_key(),
                "created_at": now_iso(),
                "last_used": None,
                "requests": 0,
            }
        ],
    }


def deep_merge(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in incoming.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class ConfigStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.data = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        base = default_config()
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                merged = deep_merge(base, loaded)
                # Preserve existing api_keys list verbatim (even if user cleared or customized it)
                if "api_keys" in loaded and isinstance(loaded["api_keys"], list):
                    merged["api_keys"] = loaded["api_keys"]
                return merged
            except Exception:
                pass
        self._write_locked(base)
        return base

    def _write_locked(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.data))

    def save(self) -> None:
        with self.lock:
            self._write_locked(self.data)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if "gateway" in patch and isinstance(patch["gateway"], dict):
                gw = patch["gateway"]
                if "host" in gw and gw["host"] in ("127.0.0.1", "0.0.0.0"):
                    self.data["gateway"]["host"] = gw["host"]
                if "port" in gw:
                    p = int(gw["port"])
                    if 1024 <= p <= 65535:
                        self.data["gateway"]["port"] = p
                if "backend_port" in gw:
                    bp = int(gw["backend_port"])
                    if 1024 <= bp <= 65535:
                        self.data["gateway"]["backend_port"] = bp
                if "require_api_key" in gw:
                    self.data["gateway"]["require_api_key"] = bool(gw["require_api_key"])
                if "allow_external_backend" in gw:
                    self.data["gateway"]["allow_external_backend"] = bool(gw["allow_external_backend"])

            if "injection" in patch and isinstance(patch["injection"], dict):
                inj = patch["injection"]
                if "model_alias" in inj:
                    alias = str(inj["model_alias"]).strip() or "Qwen4-35B-A3B"
                    self.data["injection"]["model_alias"] = alias
                if "force_disable_thinking" in inj:
                    self.data["injection"]["force_disable_thinking"] = bool(inj["force_disable_thinking"])
                if "rewrite_model_alias" in inj:
                    self.data["injection"]["rewrite_model_alias"] = bool(inj["rewrite_model_alias"])
                if "strip_system_prompt" in inj:
                    self.data["injection"]["strip_system_prompt"] = bool(inj["strip_system_prompt"])
                if "strip_tools" in inj:
                    self.data["injection"]["strip_tools"] = bool(inj["strip_tools"])
                if "default_temperature" in inj:
                    val = inj["default_temperature"]
                    if val is None or val == "":
                        self.data["injection"]["default_temperature"] = None
                    else:
                        self.data["injection"]["default_temperature"] = max(0.0, min(2.0, float(val)))

            if "active_preset" in patch:
                self.data["active_preset"] = str(patch["active_preset"] or "custom")

            if "engine_cfg" in patch and isinstance(patch["engine_cfg"], dict):
                ec = self.data["engine_cfg"]
                src = patch["engine_cfg"]
                for path_key in ("router", "lora", "placement", "draft_vocab"):
                    if path_key in src:
                        ec[path_key] = _sanitize_rel_asset(src[path_key], allow_restore=(path_key == "router"))
                if "drafter" in src and src["drafter"] in ("dflash2", "mtp", "off"):
                    ec["drafter"] = src["drafter"]
                if "kv" in src and src["kv"] in ("int8", "nvfp4", "fp16"):
                    ec["kv"] = src["kv"]
                if "spec" in src:
                    ec["spec"] = max(0, min(8, int(src["spec"])))
                if "route_prior" in src:
                    ec["route_prior"] = round(max(0.0, min(10.0, float(src["route_prior"]))), 2)
                if "route_tail_skip" in src:
                    ec["route_tail_skip"] = max(0, min(4, int(src["route_tail_skip"])))
                if "relaxed_drafting" in src:
                    ec["relaxed_drafting"] = round(max(0.0, min(0.8, float(src["relaxed_drafting"]))), 2)
                if "presence_penalty" in src:
                    ec["presence_penalty"] = round(max(0.0, min(2.0, float(src["presence_penalty"]))), 2)
                if "repetition_penalty" in src:
                    ec["repetition_penalty"] = round(max(1.0, min(1.5, float(src["repetition_penalty"]))), 2)
                if "expert_cache" in src:
                    v = str(src["expert_cache"]).strip().lower()
                    if v in ("", "auto"):
                        ec["expert_cache"] = "auto"
                    else:
                        ec["expert_cache"] = str(max(64, min(8192, int(v))))
                if "vram_reserve_mib" in src:
                    ec["vram_reserve_mib"] = max(0, min(4096, int(src["vram_reserve_mib"])))
                if "ram_reserve_mib" in src:
                    ec["ram_reserve_mib"] = max(0, min(16384, int(src["ram_reserve_mib"])))
                if "pool_workers" in src:
                    ec["pool_workers"] = max(1, min(8, int(src["pool_workers"])))
                if "max_context" in src:
                    ec["max_context"] = max(2048, min(262144, int(src["max_context"])))
                if "kv_resident" in src:
                    v = str(src["kv_resident"]).strip()
                    ec["kv_resident"] = "" if v == "" else str(max(2048, min(65536, int(v))))
                if "vision" in src and src["vision"] in ("off", "cpu", "dynamic"):
                    ec["vision"] = src["vision"]
                if "high_priority" in src:
                    ec["high_priority"] = bool(src["high_priority"])
                if "resident_budget_gib" in src:
                    v = str(src["resident_budget_gib"]).strip()
                    ec["resident_budget_gib"] = "" if v == "" else str(max(0.5, min(64.0, float(v))))
                if "adapt_every" in src:
                    v = str(src["adapt_every"]).strip()
                    ec["adapt_every"] = "" if v == "" else str(max(0, min(10000, int(v))))
                if "adapt_swaps" in src:
                    v = str(src["adapt_swaps"]).strip()
                    ec["adapt_swaps"] = "" if v == "" else str(max(0, min(512, int(v))))

            self._write_locked(self.data)
            return json.loads(json.dumps(self.data))

    def set_last_applied_router(self, router: str) -> None:
        with self.lock:
            self.data["last_applied_router"] = router
            self._write_locked(self.data)

    def create_key(self, name: str) -> dict[str, Any]:
        with self.lock:
            clean_name = (name or "client").strip()[:48] or "client"
            rec = {
                "id": secrets.token_hex(6),
                "name": clean_name,
                "key": generate_api_key(),
                "created_at": now_iso(),
                "last_used": None,
                "requests": 0,
            }
            self.data.setdefault("api_keys", []).append(rec)
            self._write_locked(self.data)
            return dict(rec)

    def delete_key(self, key_id: str) -> bool:
        with self.lock:
            keys = self.data.get("api_keys", [])
            new_keys = [k for k in keys if k.get("id") != key_id]
            if len(new_keys) == len(keys):
                return False
            self.data["api_keys"] = new_keys
            self._write_locked(self.data)
            return True

    def validate_key(self, token: str | None) -> tuple[bool, dict[str, Any] | None]:
        with self.lock:
            require = bool(self.data["gateway"].get("require_api_key", True))
            keys = self.data.get("api_keys", [])
            if not require:
                return True, None
            if not token:
                return False, None
            for rec in keys:
                if secrets.compare_digest(rec.get("key", ""), token):
                    rec["requests"] = int(rec.get("requests", 0)) + 1
                    rec["last_used"] = now_iso()
                    # Avoid disk thrash: persist lazily or every 10 hits
                    if rec["requests"] == 1 or rec["requests"] % 10 == 0:
                        self._write_locked(self.data)
                    return True, rec
            return False, None


def _sanitize_rel_asset(val: Any, allow_restore: bool = False) -> str:
    s = str(val or "").strip().replace("\\", "/")
    if not s or s.lower() == "none":
        return ""
    if allow_restore and s == "__restore__":
        return "__restore__"
    candidate = (ROOT_DIR / s).resolve()
    try:
        candidate.relative_to(PROFILES_DIR.resolve())
    except ValueError:
        raise ValueError(f"Asset path must reside inside profiles/: {s}")
    return candidate.relative_to(ROOT_DIR.resolve()).as_posix()


def scan_assets() -> dict[str, list[dict[str, Any]]]:
    routers: list[dict[str, Any]] = [
        {"value": "__restore__", "label": "Original (--restore / 原始无损 BF16 路由)", "size_mb": 40.0}
    ]
    loras: list[dict[str, Any]] = [{"value": "", "label": "None (不加载 LoRA)", "size_mb": 0.0}]
    profiles: list[dict[str, Any]] = [{"value": "", "label": "Default (引擎默认冷启动)", "size_mb": 0.0}]
    draft_vocabs: list[dict[str, Any]] = [{"value": "", "label": "Default (全量词表 / 不裁剪)", "size_mb": 0.0}]

    if PROFILES_DIR.is_dir():
        # 1. Routers: profiles/remoe/*.safetensors & profiles/remoe_v3/*.safetensors (excluding LoRA weights)
        router_files: list[Path] = []
        for sub in ("remoe_v3", "remoe"):
            d = PROFILES_DIR / sub
            if d.is_dir():
                for p in sorted(d.glob("*.safetensors")):
                    lname = p.name.lower()
                    size = p.stat().st_size
                    if any(tok in lname for tok in ("lora", "dc_sweet", "dc_turbo")):
                        continue
                    if size >= 35_000_000:
                        router_files.append(p)
        for p in router_files:
            rel = p.relative_to(ROOT_DIR).as_posix()
            routers.append({
                "value": rel,
                "label": f"{p.parent.name}/{p.name}",
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
            })

        # 2. LoRAs: profiles/**/adapter_model.safetensors
        lora_files = sorted(PROFILES_DIR.rglob("adapter_model.safetensors"))
        # Prefer remoe_v3 first for visibility
        lora_files.sort(key=lambda x: (0 if "remoe_v3" in x.parts else 1, x.as_posix()))
        for p in lora_files:
            rel = p.relative_to(ROOT_DIR).as_posix()
            short = "/".join(p.relative_to(PROFILES_DIR).parts[:-1])
            loras.append({
                "value": rel,
                "label": f"{short}/adapter_model.safetensors",
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
            })

        # 3. Expert profiles: profiles/**/*.prof
        prof_files = sorted(PROFILES_DIR.rglob("*.prof"))
        prof_files.sort(key=lambda x: (0 if "remoe_v3" in x.parts else (1 if "remoe" in x.parts else 2), x.as_posix()))
        for p in prof_files:
            rel = p.relative_to(ROOT_DIR).as_posix()
            short = p.relative_to(PROFILES_DIR).as_posix()
            profiles.append({
                "value": rel,
                "label": short,
                "size_mb": round(p.stat().st_size / 1024.0, 1),  # KiB actually, display helper
                "size_kb": round(p.stat().st_size / 1024.0, 1),
            })

        # 4. Draft vocab: profiles/draft_vocab_*.bin
        vocab_files = sorted(PROFILES_DIR.glob("draft_vocab_*.bin"))
        for p in vocab_files:
            rel = p.relative_to(ROOT_DIR).as_posix()
            draft_vocabs.append({
                "value": rel,
                "label": p.name,
                "size_kb": round(p.stat().st_size / 1024.0, 1),
            })

    return {
        "routers": routers,
        "loras": loras,
        "profiles": profiles,
        "draft_vocabs": draft_vocabs,
    }


def build_basalt_argv(config: dict[str, Any]) -> list[str]:
    binary, py_exe = find_basalt_paths()
    if not binary or not py_exe:
        raise FileNotFoundError("Cannot locate basalt.exe under E:\\newmodel\\engine\\basalt\\")
    ec = config["engine_cfg"]
    gw = config["gateway"]
    inj = config["injection"]

    args = [
        str(binary),
        "serve",
        str(DEFAULT_PACK),
        "--python",
        str(py_exe),
        "--alias",
        str(inj.get("model_alias", "Qwen4-35B-A3B")),
        "--host",
        str(gw.get("backend_host", "127.0.0.1")),
        "--port",
        str(int(gw.get("backend_port", 18080))),
        "--reasoning-effort",
        "none",
        "--gpu",
        "0",
        "--max-context",
        str(int(ec.get("max_context", 131072))),
        "--fit-max-tokens",
        "--kv",
        str(ec.get("kv", "nvfp4")),
    ]
    if int(ec.get("max_context", 4096)) >= 32768:
        kvr = str(ec.get("kv_resident") or "8192").strip()
        args += ["--kv-resident", kvr]
    vis_mode = str(ec.get("vision") or "off").strip().lower()
    if vis_mode == "cpu":
        args += ["--vision", "cpu", "--vision-cache-mib", "256"]
    elif vis_mode == "dynamic":
        args += ["--vision", "dynamic"]
    args += [
        "--vram-reserve-mib",
        str(int(ec.get("vram_reserve_mib", 384))),
        "--ram-reserve-mib",
        str(int(ec.get("ram_reserve_mib", 768))),
        "--pool-workers",
        str(int(ec.get("pool_workers", 7))),
        "--ple-io",
        "direct",
        "--ple-row-cache",
        "32768",
        "--expert-cache",
        "auto" if int(ec.get("max_context", 4096)) > 8192 else str(ec.get("expert_cache") or "auto"),
        "--prefill",
        "1024",
        "--short-read",
        "8",
        "--checkpoint-pool-mib",
        "256",
        "--prompt-cache",
        "2",
        "--prefill-cpu-share",
        "0.25",
    ]

    drafter = str(ec.get("drafter", "dflash2"))
    spec = int(ec.get("spec", 8))
    if drafter != "off" and spec > 0:
        args += ["--drafter", drafter, "--spec", str(spec)]
        if ec.get("draft_vocab"):
            args += ["--draft-vocab", str((ROOT_DIR / ec["draft_vocab"]).resolve())]
        rd = float(ec.get("relaxed_drafting") or 0.0)
        if rd > 0:
            args += ["--relaxed-drafting", str(rd)]
    else:
        args += ["--spec", "0"]

    rp = float(ec.get("route_prior") or 0.0)
    if rp > 0:
        args += ["--route-prior", str(rp)]
    rts = int(ec.get("route_tail_skip") or 0)
    if rts > 0:
        args += ["--route-tail-skip", str(rts)]

    rbg = str(ec.get("resident_budget_gib", "")).strip()
    if rbg:
        args += ["--resident-budget-gib", rbg]

    ae = str(ec.get("adapt_every", "")).strip()
    if ae and int(ae) > 0:
        args += ["--adapt-every", ae]

    asw = str(ec.get("adapt_swaps", "")).strip()
    if asw and int(asw) > 0:
        args += ["--adapt-swaps", asw]

    if ec.get("placement"):
        args += ["--expert-profile", str((ROOT_DIR / ec["placement"]).resolve())]

    if ec.get("lora"):
        args += ["--lora", str((ROOT_DIR / ec["lora"]).resolve())]

    # Clean Qwen4 sampling defaults (no destructive repetition penalties that break XML/SVG/code)
    pres_p = float(ec.get("presence_penalty", 0.0))
    rep_p = float(ec.get("repetition_penalty", 1.0))
    args += [
        "--temperature", "0.7",
        "--thinking-temperature", "0.7",
        "--top-p", "0.95",
        "--top-k", "20",
        "--thinking-loop-tokens", "32",
        "--thinking-max-codeblocks", "6",
    ]
    if pres_p > 0:
        args += ["--presence-penalty", str(pres_p), "--penalty-last-n", "256"]
    if rep_p > 1.0:
        args += ["--repetition-penalty", str(rep_p), "--penalty-last-n", "256"]

    args += ["--profile", "--wait-stats", "--decode-timing"]
    return args


class LogBuffer:
    def __init__(self, maxlen: int = 800) -> None:
        self.lock = threading.Lock()
        self.lines: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self.seq = 0

    def add(self, source: str, text: str) -> None:
        text = text.rstrip("\r\n")
        if not text:
            return
        with self.lock:
            self.seq += 1
            self.lines.append(
                {
                    "seq": self.seq,
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "src": source,
                    "msg": text,
                }
            )

    def clear(self) -> None:
        with self.lock:
            self.lines.clear()

    def snapshot(self, since: int = 0, limit: int = 300) -> tuple[int, list[dict[str, Any]]]:
        with self.lock:
            if since > 0:
                items = [x for x in self.lines if x["seq"] > since]
            else:
                items = list(self.lines)[-limit:]
            return self.seq, items


class TelemetryPoller:
    def __init__(self, interval: float = 2.0) -> None:
        self.interval = interval
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.data: dict[str, Any] = {
            "ok": False,
            "vram": None,
            "vfree": None,
            "vtotal": None,
            "temp": None,
            "gpu": None,
            "ram": None,
            "free": None,
            "commit": None,
            "ts": None,
        }
        self._thread = threading.Thread(target=self._loop, name="telemetry-poller", daemon=True)
        self._thread.start()

    def _sample(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": False, "ts": datetime.now().strftime("%H:%M:%S")}
        if _monitor_mod is None:
            out["error"] = "monitor.py unavailable"
            return out
        try:
            g = _monitor_mod.gpu()
            out.update(g)
            out["vtotal"] = int(g["vram"]) + int(g["vfree"])
            out["ok"] = True
        except Exception as e:
            out["gpu_error"] = str(e)
        try:
            m = _monitor_mod.mem()
            out.update(m)
            out["ram_total"] = int(m["ram"]) + int(m["free"])
            out["ok"] = True
        except Exception as e:
            out["mem_error"] = str(e)
        return out

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            sample = self._sample()
            with self.lock:
                self.data = sample
            self.stop_event.wait(self.interval)

    def get(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.data)

    def stop(self) -> None:
        self.stop_event.set()


class EngineManager:
    def __init__(self, store: ConfigStore, logs: LogBuffer, no_backend_touch: bool = False) -> None:
        self.store = store
        self.logs = logs
        self.no_backend_touch = no_backend_touch
        self.lock = threading.RLock()
        self._op_lock = threading.Lock()
        self.status: str = "stopped"  # stopped | patching | starting | running | stopping | error
        self.last_error: str = ""
        self.proc: subprocess.Popen | None = None
        self.job: Any = None
        self.started_at: float | None = None
        self.startup_info: dict[str, Any] = {}
        self.live_metrics: dict[str, Any] = {}
        self._stop_requested = False
        self.optimizing: bool = False
        self.last_opt_result: dict[str, Any] = {}

    def optimize_async(self) -> tuple[bool, str]:
        if self.no_backend_touch:
            return False, "Auto-optimize disabled in safe mode."
        with self.lock:
            if self.optimizing:
                return False, "Auto-optimize is already running."
            if not self.is_running():
                return False, "Start the engine first before running Auto-Optimize."
            self.optimizing = True
        threading.Thread(target=self._run_optimize_sequence, name="engine-optimizer", daemon=True).start()
        return True, "一键测速调优已启动（基准测速 → 应用优化 → 复测，变慢>3%自动回滚）"

    def _quick_bench(self, host: str, port: int) -> tuple[float, bool]:
        """Run a concise ~220-token benchmark directly against local Basalt and return (tok/s, clean)."""
        prompt = "请用清晰的要点总结 MoE 混合专家模型在 6GB 显存上如何通过专家缓存与投机解码加速，约 180 字。"
        body = json.dumps({
            "model": self.store.get()["injection"].get("model_alias", "Qwen4-35B-A3B"),
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "none",
            "max_tokens": 260,
            "temperature": 0.6,
        }).encode("utf-8")
        conn: http.client.HTTPConnection | None = None
        try:
            t0 = time.monotonic()
            conn = http.client.HTTPConnection(host, port, timeout=120.0)
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            dt = max(0.1, time.monotonic() - t0)
            if resp.status != 200:
                return 0.0, False
            data = json.loads(raw.decode("utf-8", "replace"))
            txt = (data.get("choices", [{}])[0].get("message", {}).get("content") or "")
            usage = data.get("usage") or {}
            comp_tok = int(usage.get("completion_tokens") or max(1, len(txt) // 2))
            tps = round(comp_tok / dt, 1)
            # Check for gibberish or heavy loop
            bad = bool(re.search(r"([a-zA-Z0-9])\1{9,}|([a-zA-Z]{2,5})\2{4,}", txt))
            if len(txt) >= 120:
                grams = [txt[i : i + 12] for i in range(0, len(txt) - 12, 4)]
                rep = 1.0 - len(set(grams)) / max(1, len(grams))
                if rep > 0.15:
                    bad = True
            return tps, (not bad and len(txt) >= 60)
        except Exception as e:
            self.logs.add("panel", f"[opt] Benchmark error: {e}")
            return 0.0, False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _run_optimize_sequence(self) -> None:
        try:
            cfg_before = self.store.get()
            gw = cfg_before["gateway"]
            host, port = str(gw.get("backend_host", "127.0.0.1")), int(gw.get("backend_port", 18080))
            self.logs.add("panel", "[opt] Step 1/3: Measuring baseline speed & quality...")
            base_tps, base_ok = self._quick_bench(host, port)
            self.logs.add("panel", f"[opt] Baseline: {base_tps:.1f} tok/s (clean={base_ok})")

            ec = dict(cfg_before["engine_cfg"])
            cand = dict(ec)
            # Build safe candidate optimization step (never touches router weights unless already optimal)
            cand["high_priority"] = True
            cand["kv"] = "nvfp4"
            cand["kv_resident"] = "8192"
            cand["vram_reserve_mib"] = min(int(ec.get("vram_reserve_mib", 384)), 320)
            cand["ram_reserve_mib"] = 768
            cand["pool_workers"] = 7
            cand["placement"] = "profiles/remoe_v3/remoe_v3_code_1240.prof"
            if float(ec.get("route_prior", 0)) < 5.0:
                cand["route_prior"] = 5.0
                cand["route_tail_skip"] = 1
                cand["relaxed_drafting"] = 0.35
            elif int(ec.get("vram_reserve_mib", 384)) > 288:
                cand["vram_reserve_mib"] = 288
                cand["kv_resident"] = "4096"

            if cand == ec:
                res = {"action": "already_optimal", "base_tps": base_tps, "new_tps": base_tps, "rolled_back": False}
                with self.lock:
                    self.last_opt_result = res
                self.logs.add("panel", f"[opt] Already at optimal sweet-spot ({base_tps:.1f} tok/s). No change needed.")
                return

            self.logs.add(
                "panel",
                f"[opt] Step 2/3: Testing candidate (kv_resident={cand['kv_resident']}, vram_res={cand['vram_reserve_mib']}, rp={cand['route_prior']}, ts={cand['route_tail_skip']}, rx={cand['relaxed_drafting']}, high_prio=True)...",
            )
            self.store.update({"engine_cfg": cand})
            self._run_start_sequence(restart=True)
            if not self.is_running():
                raise RuntimeError("Candidate failed to start; rolling back.")

            # Tiny warmup + real bench
            self._quick_bench(host, port)
            self.logs.add("panel", "[opt] Step 3/3: Re-benchmarking candidate...")
            new_tps, new_ok = self._quick_bench(host, port)
            self.logs.add("panel", f"[opt] Candidate: {new_tps:.1f} tok/s (clean={new_ok}) vs baseline {base_tps:.1f} tok/s")

            # Auto-rollback if slower by >3% or quality failed
            if (not new_ok) or (base_tps > 0 and new_tps < base_tps * 0.97):
                self.logs.add("panel", "[opt] Candidate slower (>3%) or failed quality check -> AUTO-ROLLBACK!")
                self.store.update({"engine_cfg": ec})
                self._run_start_sequence(restart=True)
                res = {"action": "rolled_back", "base_tps": base_tps, "new_tps": new_tps, "rolled_back": True}
            else:
                delta_pct = round(100.0 * (new_tps - base_tps) / max(0.1, base_tps), 1) if base_tps > 0 else 0.0
                self.logs.add("panel", f"[opt] KEPT optimized config! {base_tps:.1f} -> {new_tps:.1f} tok/s ({delta_pct:+.1f}%)")
                res = {"action": "kept", "base_tps": base_tps, "new_tps": new_tps, "delta_pct": delta_pct, "rolled_back": False}
            with self.lock:
                self.last_opt_result = res
        except Exception as e:
            self.logs.add("panel", f"[opt] Optimize error: {e} -> restoring previous config.")
            try:
                self.store.update({"engine_cfg": cfg_before["engine_cfg"]})
                self._run_start_sequence(restart=True)
            except Exception:
                pass
            with self.lock:
                self.last_opt_result = {"action": "error_rolled_back", "error": str(e), "rolled_back": True}
        finally:
            with self.lock:
                self.optimizing = False

    def is_running(self) -> bool:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None and self.status == "running":
                return True
            return False

    def can_proxy_backend(self) -> bool:
        if self.no_backend_touch:
            return False
        with self.lock:
            if self.proc is not None and self.proc.poll() is None and self.status == "running":
                return True
        cfg = self.store.get()
        return bool(cfg["gateway"].get("allow_external_backend", False))

    def info(self) -> dict[str, Any]:
        with self.lock:
            pid = self.proc.pid if (self.proc is not None and self.proc.poll() is None) else None
            uptime = round(time.monotonic() - self.started_at, 1) if (self.started_at and self.status == "running") else 0.0
            cfg = self.store.get()
            try:
                cmd_preview = " ".join(build_basalt_argv(cfg))
            except Exception as e:
                cmd_preview = f"<error: {e}>"
            return {
                "status": self.status,
                "pid": pid,
                "uptime_s": uptime,
                "last_error": self.last_error,
                "applied_router": cfg.get("last_applied_router"),
                "configured_router": cfg["engine_cfg"].get("router"),
                "router_needs_patch": cfg.get("last_applied_router") != cfg["engine_cfg"].get("router"),
                "startup_info": dict(self.startup_info),
                "live_metrics": dict(self.live_metrics),
                "command_preview": cmd_preview,
                "no_backend_touch": self.no_backend_touch,
                "optimizing": self.optimizing,
                "last_opt_result": dict(self.last_opt_result),
            }

    def start_async(self, restart: bool = False) -> tuple[bool, str]:
        if self.no_backend_touch:
            return False, "Server started with --no-autostart / safe test mode; engine launch disabled."
        t = threading.Thread(
            target=self._run_start_sequence,
            args=(restart,),
            name="engine-starter",
            daemon=True,
        )
        t.start()
        return True, "Engine restart queued" if restart else "Engine start queued"

    def stop_async(self) -> tuple[bool, str]:
        t = threading.Thread(target=self.stop_sync, name="engine-stopper", daemon=True)
        t.start()
        return True, "Engine stop queued"

    def stop_sync(self) -> None:
        with self._op_lock:
            self._stop_process_locked()

    def _stop_process_locked(self) -> None:
        with self.lock:
            proc = self.proc
            job = self.job
            if proc is None:
                if self.status not in ("stopped", "error"):
                    self.status = "stopped"
                return
            self._stop_requested = True
            self.status = "stopping"
        self.logs.add("panel", f"Stopping basalt.exe (PID={proc.pid})...")
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.logs.add("panel", "Force killing basalt.exe...")
                    proc.kill()
                    proc.wait(timeout=5)
        except Exception as e:
            self.logs.add("panel", f"Stop warning: {e}")
        finally:
            close_job_handle(job)
            with self.lock:
                self.proc = None
                self.job = None
                self.started_at = None
                self.status = "stopped"
                self._stop_requested = False
            self.logs.add("panel", "Engine stopped.")

    def _run_start_sequence(self, restart: bool) -> None:
        with self._op_lock:
            if restart:
                self._stop_process_locked()
            else:
                with self.lock:
                    if self.proc is not None and self.proc.poll() is None:
                        self.logs.add("panel", "Engine is already running.")
                        return

            cfg = self.store.get()
            desired_router = cfg["engine_cfg"].get("router") or "__restore__"
            applied_router = cfg.get("last_applied_router")

            # Step 1: Patch router weights if needed (only when engine is stopped)
            if desired_router != applied_router:
                with self.lock:
                    self.status = "patching"
                    self.last_error = ""
                if desired_router == "__restore__":
                    patch_arg = "--restore"
                    self.logs.add("patch", "Restoring original BF16 routers (--restore)...")
                else:
                    patch_arg = str((ROOT_DIR / desired_router).resolve())
                    self.logs.add("patch", f"Patching router weights -> {desired_router} ...")
                try:
                    p = subprocess.Popen(
                        [sys.executable, "-u", str(PATCH_SCRIPT), patch_arg],
                        cwd=str(ROOT_DIR),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    assert p.stdout is not None
                    for line in p.stdout:
                        self.logs.add("patch", line)
                    rc = p.wait()
                    if rc != 0:
                        msg = f"patch_remoe_basalt.py failed with exit code {rc}"
                        self.logs.add("panel", f"ERROR: {msg}")
                        with self.lock:
                            self.status = "error"
                            self.last_error = msg
                        return
                    self.store.set_last_applied_router(desired_router)
                    self.logs.add("patch", f"Router applied and verified: {desired_router}")
                except Exception as e:
                    msg = f"Router patch failed: {e}"
                    self.logs.add("panel", f"ERROR: {msg}")
                    with self.lock:
                        self.status = "error"
                        self.last_error = msg
                    return

            # Step 2: Check backend port availability
            backend_host = str(cfg["gateway"].get("backend_host", "127.0.0.1"))
            backend_port = int(cfg["gateway"].get("backend_port", 18080))
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind((backend_host, backend_port))
            except OSError as e:
                msg = f"Backend port {backend_host}:{backend_port} is already in use ({e}). Stop any running benchmark or basalt instance first."
                self.logs.add("panel", f"ERROR: {msg}")
                with self.lock:
                    self.status = "error"
                    self.last_error = msg
                return

            # Step 3: Launch basalt.exe inside a Windows Job Object
            try:
                argv = build_basalt_argv(cfg)
            except Exception as e:
                msg = f"Cannot build launch command: {e}"
                self.logs.add("panel", f"ERROR: {msg}")
                with self.lock:
                    self.status = "error"
                    self.last_error = msg
                return

            with self.lock:
                self.status = "starting"
                self.last_error = ""
                self.startup_info = {}
                self.live_metrics = {}
                self._stop_requested = False

            high_prio = bool(cfg["engine_cfg"].get("high_priority", True))
            prio_label = "HIGH priority" if high_prio else "NORMAL priority"
            self.logs.add("panel", f"Launching basalt.exe ({prio_label}) on {backend_host}:{backend_port} ...")
            try:
                cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                if high_prio and os.name == "nt":
                    cflags |= 0x00000080  # HIGH_PRIORITY_CLASS (protects AVX-512 expert pool threads)
                proc = subprocess.Popen(
                    argv,
                    cwd=str(ROOT_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    creationflags=cflags,
                    env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"),
                )
                job = create_job_for(proc)
            except Exception as e:
                msg = f"Failed to start basalt.exe: {e}"
                self.logs.add("panel", f"ERROR: {msg}")
                with self.lock:
                    self.status = "error"
                    self.last_error = msg
                return

            with self.lock:
                self.proc = proc
                self.job = job
                self.started_at = time.monotonic()

            threading.Thread(
                target=self._stream_proc_output,
                args=(proc,),
                name="basalt-stdout",
                daemon=True,
            ).start()

            # Step 4: Poll /health until ready
            deadline = time.monotonic() + 240.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    with self.lock:
                        if not self._stop_requested:
                            self.status = "error"
                            self.last_error = f"basalt.exe exited early with code {proc.returncode}"
                            self.logs.add("panel", f"ERROR: {self.last_error}")
                    close_job_handle(job)
                    with self.lock:
                        if self.proc is proc:
                            self.proc = None
                            self.job = None
                    return
                if self._health_check(backend_host, backend_port):
                    ready = True
                    break
                time.sleep(0.5)

            if not ready:
                self.logs.add("panel", "ERROR: basalt.exe health check timed out after 240s.")
                self._stop_process_locked()
                with self.lock:
                    self.status = "error"
                    self.last_error = "Engine startup timed out (240s)"
                return

            elapsed = round(time.monotonic() - (self.started_at or time.monotonic()), 1)
            with self.lock:
                self.status = "running"
                self.last_error = ""
            self.logs.add("panel", f"basalt.exe READY in {elapsed}s on http://{backend_host}:{backend_port}")

    def _health_check(self, host: str, port: int) -> bool:
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 200:
                data = json.loads(raw.decode("utf-8", "replace"))
                return bool(data.get("loaded")) or data.get("status") == "ok"
        except Exception:
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return False

    def _stream_proc_output(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                if not line:
                    continue
                self.logs.add("basalt", line)
                self._parse_log_line(line)
        except Exception as e:
            self.logs.add("panel", f"Log reader stopped: {e}")
        finally:
            rc = proc.wait()
            with self.lock:
                if self.proc is proc:
                    was_stop = self._stop_requested
                    self.proc = None
                    close_job_handle(self.job)
                    self.job = None
                    self.started_at = None
                    if not was_stop and self.status in ("running", "starting"):
                        self.status = "error"
                        self.last_error = f"basalt.exe exited unexpectedly (code {rc})"
                        self.logs.add("panel", f"ERROR: {self.last_error}")

    def _parse_log_line(self, line: str) -> None:
        with self.lock:
            m = re.search(r"expert cache (\d+) slots,\s*([\d.]+)\s*GiB", line)
            if m:
                self.startup_info["vram_slots"] = f"{m.group(1)} slots ({m.group(2)} GiB)"
            m = re.search(r"RAM budget ([\d.]+) GiB:\s*(\d+) of the ([\d.]+) GiB", line)
            if m:
                self.startup_info["ram_experts"] = f"{m.group(2)} experts ({m.group(1)} / {m.group(3)} GiB)"
            for field, key in (("hit", "vram_hit_pct"), ("pcie", "pcie_pct"), ("ssd", "ssd_pct")):
                mm = re.search(r"\b" + field + r"=([\d.]+)%", line)
                if mm:
                    self.live_metrics[key] = float(mm.group(1))
            mm = re.search(r"decode expert cache hit rate:\s*([\d.]+)%", line)
            if mm:
                self.live_metrics["vram_hit_pct"] = float(mm.group(1))
            mm = re.search(r"drafts accepted (\d+) of (\d+)", line)
            if mm and int(mm.group(2)) > 0:
                self.live_metrics["accept_pct"] = round(100.0 * int(mm.group(1)) / int(mm.group(2)), 1)


def apply_request_injection(
    path: str, raw_body: bytes, config: dict[str, Any], logs: LogBuffer | None = None
) -> bytes:
    if not raw_body:
        return raw_body
    inj = config["injection"]
    try:
        obj = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return raw_body
    if not isinstance(obj, dict):
        return raw_body

    changed = False
    stripped_notes: list[str] = []

    strip_sys = bool(inj.get("strip_system_prompt", False))
    strip_tls = bool(inj.get("strip_tools", False))
    if strip_sys or strip_tls:
        if path.startswith("/v1/chat/completions"):
            if strip_sys:
                msgs = obj.get("messages")
                if isinstance(msgs, list):
                    kept = [m for m in msgs if not (isinstance(m, dict) and m.get("role") in ("system", "developer"))]
                    removed_sys = len(msgs) - len(kept)
                    if removed_sys > 0 and kept:
                        obj["messages"] = kept
                        changed = True
                        stripped_notes.append(f"{removed_sys} system msg")
            if strip_tls:
                for tk in ("tools", "tool_choice", "functions", "function_call", "parallel_tool_calls"):
                    if tk in obj:
                        val = obj.pop(tk)
                        changed = True
                        if tk in ("tools", "functions") and isinstance(val, list) and val:
                            stripped_notes.append(f"{len(val)} {tk}")
        elif path.startswith("/v1/messages"):
            if strip_sys and "system" in obj:
                obj.pop("system", None)
                changed = True
                stripped_notes.append("anthropic system")
            if strip_tls:
                for tk in ("tools", "tool_choice"):
                    if tk in obj:
                        val = obj.pop(tk)
                        changed = True
                        if tk == "tools" and isinstance(val, list) and val:
                            stripped_notes.append(f"{len(val)} tools")
        elif path.startswith("/v1/responses"):
            if strip_sys:
                if "instructions" in obj:
                    obj.pop("instructions", None)
                    changed = True
                    stripped_notes.append("instructions")
                inp = obj.get("input")
                if isinstance(inp, list):
                    kept = [m for m in inp if not (isinstance(m, dict) and m.get("role") in ("system", "developer"))]
                    removed_sys = len(inp) - len(kept)
                    if removed_sys > 0 and kept:
                        obj["input"] = kept
                        changed = True
                        stripped_notes.append(f"{removed_sys} system input")
            if strip_tls:
                for tk in ("tools", "tool_choice", "parallel_tool_calls"):
                    if tk in obj:
                        val = obj.pop(tk)
                        changed = True
                        if tk == "tools" and isinstance(val, list) and val:
                            stripped_notes.append(f"{len(val)} tools")

    alias = inj.get("model_alias") or "Qwen4-35B-A3B"
    if inj.get("rewrite_model_alias", True):
        if obj.get("model") != alias:
            obj["model"] = alias
            changed = True
    elif not obj.get("model"):
        obj["model"] = alias
        changed = True

    default_temp = inj.get("default_temperature")
    if default_temp is not None and ("temperature" not in obj or obj["temperature"] is None):
        obj["temperature"] = float(default_temp)
        changed = True

    has_explicit_thinking = (
        ("reasoning_effort" in obj and obj["reasoning_effort"] is not None)
        or ("thinking" in obj and obj["thinking"] is not None)
        or (isinstance(obj.get("chat_template_kwargs"), dict) and "enable_thinking" in obj["chat_template_kwargs"])
    )
    if path.startswith("/v1/chat/completions") and not has_explicit_thinking:
        want_thinking = not bool(inj.get("force_disable_thinking", True))
        ctk = obj.get("chat_template_kwargs")
        if ctk is None:
            obj["chat_template_kwargs"] = {"enable_thinking": want_thinking}
            changed = True
        elif isinstance(ctk, dict):
            ctk["enable_thinking"] = want_thinking
            changed = True

    # Safeguard for agent clients (like dsh) that miscompute max_tokens = max(1, client_ctx - prompt_tokens)
    if len(raw_body) > 2000:
        for mk in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            if mk in obj and isinstance(obj[mk], (int, float)) and obj[mk] <= 16:
                obj[mk] = 8192
                changed = True

    if not changed:
        return raw_body
    out_bytes = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    if stripped_notes and logs is not None:
        logs.add("proxy", f"Pure Mode stripped {', '.join(stripped_notes)} ({len(raw_body)}B -> {len(out_bytes)}B)")
    return out_bytes


class PanelHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        store: ConfigStore,
        engine: EngineManager,
        telemetry: TelemetryPoller,
        logs: LogBuffer,
    ) -> None:
        self.store = store
        self.engine = engine
        self.telemetry = telemetry
        self.logs = logs
        super().__init__(server_address, handler_cls)


class PanelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: PanelHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console clean; only log errors or proxy calls if needed
        pass

    def _set_nodelay(self) -> None:
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _send_html(self, status: int, html_bytes: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(html_bytes)
        self.wfile.flush()

    def _read_body(self) -> bytes:
        cl = self.headers.get("Content-Length")
        if cl is not None:
            n = int(cl)
            return self.rfile.read(n) if n > 0 else b""
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            buf = bytearray()
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                size = int(line.split(b";", 1)[0].strip(), 16)
                if size == 0:
                    self.rfile.readline()
                    break
                buf.extend(self.rfile.read(size))
                self.rfile.readline()
            return bytes(buf)
        return b""

    def _read_json_body(self) -> dict[str, Any]:
        raw = self._read_body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _extract_api_key(self) -> str | None:
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        xkey = self.headers.get("x-api-key")
        if xkey:
            return xkey.strip()
        return None

    def _require_v1_auth(self) -> bool:
        token = self._extract_api_key()
        ok, _ = self.server.store.validate_key(token)
        if not ok:
            self._send_json(
                401,
                {
                    "error": {
                        "message": "Invalid or missing API key. Provide 'Authorization: Bearer sk-stq-...' or 'x-api-key' header.",
                        "type": "authentication_error",
                        "code": "invalid_api_key",
                    }
                },
            )
            return False
        return True

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if not INDEX_PATH.is_file():
                self._send_json(500, {"error": "index.html not found"})
                return
            self._send_html(200, INDEX_PATH.read_bytes())
            return

        if path == "/api/state":
            since = int(qs.get("since", ["0"])[0] or "0")
            seq, log_items = self.server.logs.snapshot(since=since, limit=300)
            cfg = self.server.store.get()
            self._send_json(
                200,
                {
                    "engine": self.server.engine.info(),
                    "config": {
                        "gateway": cfg["gateway"],
                        "injection": cfg["injection"],
                        "active_preset": cfg.get("active_preset", "custom"),
                        "last_applied_router": cfg.get("last_applied_router"),
                        "engine_cfg": cfg["engine_cfg"],
                    },
                    "keys": cfg.get("api_keys", []),
                    "assets": scan_assets(),
                    "presets": PRESETS,
                    "tiers": QUALITY_SPEED_TIERS,
                    "telemetry": self.server.telemetry.get(),
                    "log_seq": seq,
                    "logs": log_items,
                },
            )
            return

        if path == "/api/telemetry":
            since = int(qs.get("since", ["0"])[0] or "0")
            seq, log_items = self.server.logs.snapshot(since=since, limit=200)
            self._send_json(
                200,
                {
                    "telemetry": self.server.telemetry.get(),
                    "engine": self.server.engine.info(),
                    "log_seq": seq,
                    "logs": log_items,
                },
            )
            return

        if path == "/api/keys":
            cfg = self.server.store.get()
            self._send_json(
                200,
                {
                    "require_api_key": bool(cfg["gateway"].get("require_api_key", True)),
                    "keys": cfg.get("api_keys", []),
                },
            )
            return

        if path == "/health":
            self._handle_health()
            return

        if path == "/v1/models":
            if not self._require_v1_auth():
                return
            self._handle_v1_models()
            return

        self._send_json(404, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/config":
            try:
                body = self._read_json_body()
                updated = self.server.store.update(body)
                self.server.logs.add("panel", "Configuration saved.")
                self._send_json(200, {"ok": True, "config": updated, "engine": self.server.engine.info()})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/engine/start":
            try:
                body = self._read_json_body()
                if body:
                    self.server.store.update(body)
                ok, msg = self.server.engine.start_async(restart=False)
                self._send_json(200 if ok else 409, {"ok": ok, "message": msg, "engine": self.server.engine.info()})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/engine/restart":
            try:
                body = self._read_json_body()
                if body:
                    self.server.store.update(body)
                ok, msg = self.server.engine.start_async(restart=True)
                self._send_json(200 if ok else 409, {"ok": ok, "message": msg, "engine": self.server.engine.info()})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/engine/stop":
            ok, msg = self.server.engine.stop_async()
            self._send_json(200, {"ok": ok, "message": msg, "engine": self.server.engine.info()})
            return

        if path == "/api/optimize":
            ok, msg = self.server.engine.optimize_async()
            self._send_json(200 if ok else 409, {"ok": ok, "message": msg, "engine": self.server.engine.info()})
            return

        if path == "/api/launch":
            try:
                body = self._read_json_body()
                target = str(body.get("target") or "").strip()
                allowed = {
                    "pi_pure": (["cmd.exe", "/c", "start", "Maho Engine - pi Pure", "cmd.exe", "/k", str(ROOT_DIR / "Start-Pi-Pure.cmd")], "纯净联网版 pi"),
                    "pi_agent": (["cmd.exe", "/c", "start", "Maho Engine - pi Agent", "cmd.exe", "/k", str(ROOT_DIR / "Start-Pi-Agent.cmd")], "Agent 编程版 pi"),
                    "gate28": (["cmd.exe", "/c", "start", "Maho Engine - Gate-28", "cmd.exe", "/k", f"python -u \"{ROOT_DIR / 'benchmarks' / 'quality_gate28.py'}\""], "Gate-28 28题验脑测试"),
                    "explorer": (["explorer.exe", str(ROOT_DIR)], "Maho Engine 文件夹"),
                }
                if target not in allowed:
                    self._send_json(400, {"ok": False, "error": f"Unknown launch target: {target}"})
                    return
                cmd, label = allowed[target]
                subprocess.Popen(cmd, cwd=str(ROOT_DIR))
                self.server.logs.add("panel", f"Launched {label} ({target}).")
                self._send_json(200, {"ok": True, "message": f"已弹出启动：{label}"})
            except Exception as e:
                self._send_json(500, {"ok": False, "error": str(e)})
            return

        if path == "/api/logs/clear":
            self.server.logs.clear()
            self._send_json(200, {"ok": True})
            return

        if path == "/api/keys":
            try:
                body = self._read_json_body()
                rec = self.server.store.create_key(str(body.get("name", "client")))
                self.server.logs.add("panel", f"Created API key '{rec['name']}' ({rec['key'][:12]}...).")
                self._send_json(201, {"ok": True, "key": rec})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path in ("/api/keys/settings", "/api/keys/toggle"):
            try:
                body = self._read_json_body()
                if "require_api_key" not in body:
                    self._send_json(400, {"ok": False, "error": "Missing require_api_key"})
                    return
                updated = self.server.store.update({"gateway": {"require_api_key": bool(body["require_api_key"])}})
                state_str = "ENABLED" if updated["gateway"]["require_api_key"] else "DISABLED"
                self.server.logs.add("panel", f"API key authentication {state_str}.")
                self._send_json(200, {"ok": True, "require_api_key": updated["gateway"]["require_api_key"]})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path in ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"):
            if not self._require_v1_auth():
                return
            self._proxy_request("POST", self.path)
            return

        self._send_json(404, {"error": f"Unknown route: {path}"})

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/keys/"):
            key_id = path[len("/api/keys/") :].strip("/")
            if not key_id:
                self._send_json(400, {"ok": False, "error": "Missing key id"})
                return
            deleted = self.server.store.delete_key(key_id)
            if deleted:
                self.server.logs.add("panel", f"Revoked API key id={key_id}.")
                self._send_json(200, {"ok": True, "deleted": key_id})
            else:
                self._send_json(404, {"ok": False, "error": "Key not found"})
            return

        self._send_json(404, {"error": f"Unknown route: {path}"})

    def _handle_health(self) -> None:
        if self.server.engine.can_proxy_backend():
            cfg = self.server.store.get()
            gw = cfg["gateway"]
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection(gw["backend_host"], int(gw["backend_port"]), timeout=2.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                raw = resp.read()
                data = json.loads(raw.decode("utf-8", "replace"))
                data["gateway"] = "ok"
                data["engine_status"] = self.server.engine.status
                self._send_json(resp.status, data)
                return
            except Exception:
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        st = self.server.engine.status
        self._send_json(
            200,
            {
                "status": "ok" if st == "running" else st,
                "loaded": st == "running",
                "gateway": "ok",
                "engine_status": st,
            },
        )

    def _handle_v1_models(self) -> None:
        cfg = self.server.store.get()
        alias = cfg["injection"].get("model_alias", "Qwen4-35B-A3B")
        engine_status = self.server.engine.status

        if self.server.engine.can_proxy_backend():
            gw = cfg["gateway"]
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection(gw["backend_host"], int(gw["backend_port"]), timeout=2.5)
                conn.request("GET", "/v1/models")
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status == 200:
                    data = json.loads(raw.decode("utf-8", "replace"))
                    if isinstance(data, dict):
                        data["engine_status"] = engine_status
                    self._send_json(200, data)
                    return
            except Exception:
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        self._send_json(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": alias,
                        "object": "model",
                        "created": 1735516800,
                        "owned_by": "basalt-stq-local",
                        "status": engine_status,
                    }
                ],
                "engine_status": engine_status,
            },
        )

    def _proxy_request(self, method: str, target_path: str) -> None:
        if not self.server.engine.can_proxy_backend():
            st = self.server.engine.status
            self._send_json(
                503,
                {
                    "error": {
                        "message": f"Basalt inference engine is currently '{st}'. Start the engine from the Web Control Panel first.",
                        "type": "service_unavailable",
                        "code": "engine_not_running",
                        "engine_status": st,
                    }
                },
            )
            return

        cfg = self.server.store.get()
        gw = cfg["gateway"]
        raw_body = self._read_body()
        if method == "POST":
            raw_body = apply_request_injection(target_path, raw_body, cfg, logs=self.server.logs)

        fwd_headers: dict[str, str] = {}
        for k, v in self.headers.items():
            lk = k.lower()
            if lk in (
                "host",
                "content-length",
                "transfer-encoding",
                "connection",
                "keep-alive",
                "proxy-authenticate",
                "proxy-authorization",
                "te",
                "trailers",
                "upgrade",
                "authorization",
                "x-api-key",
                "accept-encoding",
            ):
                continue
            fwd_headers[k] = v
        fwd_headers["Content-Type"] = self.headers.get("Content-Type", "application/json")
        fwd_headers["Content-Length"] = str(len(raw_body))
        fwd_headers["Connection"] = "close"

        self._set_nodelay()
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(gw["backend_host"], int(gw["backend_port"]), timeout=600.0)
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except Exception:
                    pass
            conn.request(method, target_path, body=raw_body, headers=fwd_headers)
            resp = conn.getresponse()

            ctype = resp.getheader("Content-Type") or "application/json"
            is_sse = "text/event-stream" in ctype.lower()
            upstream_chunked = "chunked" in (resp.getheader("Transfer-Encoding") or "").lower()
            use_streaming = is_sse or upstream_chunked or (resp.getheader("Content-Length") is None)

            if use_streaming:
                is_http11 = self.request_version == "HTTP/1.1"
                self.send_response(resp.status, resp.reason)
                self._send_cors_headers()
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache, no-transform")
                self.send_header("X-Accel-Buffering", "no")
                if is_http11:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "keep-alive")
                else:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()

                while True:
                    # read1() returns immediately when any bytes arrive from socket (zero buffering)
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    if is_http11:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                    else:
                        self.wfile.write(chunk)
                    self.wfile.flush()

                if is_http11:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            else:
                body = resp.read()
                self.send_response(resp.status, resp.reason)
                self._send_cors_headers()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Client cancelled stream
            pass
        except Exception as e:
            self.server.logs.add("proxy", f"Proxy error on {target_path}: {e}")
            try:
                self._send_json(
                    502,
                    {
                        "error": {
                            "message": f"Upstream Basalt engine error: {e}",
                            "type": "upstream_error",
                            "code": "bad_gateway",
                        }
                    },
                )
            except Exception:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B STQ Basalt Web Control Panel & API Gateway")
    parser.add_argument("--host", help="Override bind host (e.g. 127.0.0.1 or 0.0.0.0)")
    parser.add_argument("--port", type=int, help="Override bind port (default from config.json, 8000)")
    parser.add_argument("--autostart", action="store_true", help="Automatically start basalt.exe on panel boot")
    parser.add_argument(
        "--no-autostart",
        action="store_true",
        help="Safe mode: never start basalt.exe and never probe backend port 18080",
    )
    args = parser.parse_args()

    store = ConfigStore(CONFIG_PATH)
    cfg = store.get()
    host = args.host or cfg["gateway"].get("host", "127.0.0.1")
    port = args.port or int(cfg["gateway"].get("port", 8000))

    logs = LogBuffer(maxlen=800)
    telemetry = TelemetryPoller(interval=2.0)
    engine = EngineManager(store, logs, no_backend_touch=args.no_autostart)

    logs.add("panel", f"STQ Basalt Control Panel ready on http://{host}:{port}")
    if args.no_autostart:
        logs.add("panel", "Running in --no-autostart safe mode (backend port untouched).")
    elif args.autostart:
        engine.start_async(restart=False)

    httpd = PanelHTTPServer((host, port), PanelHandler, store, engine, telemetry, logs)

    def _shutdown(*_args: Any) -> None:
        telemetry.stop()
        engine.stop_sync()

    atexit.register(_shutdown)

    def _sig_handler(signum: int, _frame: Any) -> None:
        logs.add("panel", f"Signal {signum} received, shutting down...")
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig_handler)
        except Exception:
            pass

    print(f"[STQ Panel] Listening on http://{host}:{port}  (OpenAI base: http://127.0.0.1:{port}/v1)", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        _shutdown()


if __name__ == "__main__":
    main()
