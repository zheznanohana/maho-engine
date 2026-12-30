# ✨ Maho Engine（魔法引擎）· 6 GB VRAM 35B MoE Turbo Toolkit

[![License](https://img.shields.io/badge/License-PolyForm--Noncommercial--1.0.0-d97706)](LICENSE)
[![Commercial](https://img.shields.io/badge/Commercial-Contact%20Author-6366f1)](COMMERCIAL-LICENSE.md)
![GPU](https://img.shields.io/badge/GPU-RTX%203060%20Laptop%206GB-0ea5e9)
![Speed](https://img.shields.io/badge/Sweet%20Spot-71.6%20(Peak%20104.3)%20tok%2Fs-22c55e)

> **Maho Engine（魔法引擎）— Running a 35B MoE LLM (`Qwen4-35B-A3B`) on a 6 GB RTX 3060 Laptop GPU at 71.6 avg / 104.3 peak tok/s** via Hardware-Aware ReMoE Router Distillation, D+C Shared-Expert LoRA, Bilingual NVFP4 `DFlash 2` Speculative Distillation, Exact-Slot Latency Profiling, 8-Core AVX-512 `HIGH_PRIORITY` Scheduling, a **6-Tier Quality↔Speed Slider**, Auto-Optimize with Rollback, Gate-28 Quality Suite, and a Zero-Dependency Local API Control Panel (ready for `pi`, `dsh`, and any OpenAI/Anthropic client).

[中文完整消融与技术报告 (REPORT_ZH.md)](REPORT_ZH.md) · [6-Tier 100-Pt Ablation Report (ABLATION_REPORT.md)](ABLATION_REPORT.md) · [Colab L4 Distillation Guide (colab/README.md)](colab/README.md) · [Download Trained Weights (Releases)](https://github.com/zheznanohana/qwen4-35b-6gb-turbo/releases/tag/v1.0.0)

---

## Highlights & Real Measured Benchmarks (RTX 3060 Laptop 6 GB)

**Test Rig:** RTX 3060 Laptop 6 GB (**ReBAR 8192 MiB** / PCIe Gen4×8 / **Ampere full BF16 Tensor Core unlocked** via [`nv-uefi-unlocker/ssdiag`](https://github.com/physicsdolphin/nv-uefi-unlocker/blob/main/tools/ssdiag/README.md) *wurawaza*) · Intel Core i7-11800H (8C/16T AVX-512F/VNNI) · 16 GB DDR4-3200 · WD Blue SN570 NVMe · Windows 11  
> *Note: Unlocking Ampere's full BF16 Tensor Core throughput (`nv-uefi-unlocker` / `ssdiag`) + ReBAR is an important part of reproducing the exact prefill (`310–356 tok/s`) and peak decode numbers below.*
**Base Pack:** [`Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt`](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) (22.80 GiB, 40 layers × 256 routed experts + 1 shared expert, top-8) on [Basalt-Ampere](https://github.com/jemo19/basalt)

Every single benchmark below is **automatically audited for n-gram repetition, valid JSON, valid Python classes/functions, and exact math answers** — degenerate loops are explicitly disqualified!

| Tier / Preset | Long Chinese (512 tok) | Python LRU (`code`) | 12-City JSON (`struct`) | Short JSON | Python | Math (`ans=18`) | Chat | English | Quality Audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0. Prior Baseline (`IQ3_XXS`)** | 19.6 tok/s | — | — | — | — | — | — | — | Clean |
| **1. Stock STQ Lossless (DFlash2 orig)** | 24.1 tok/s | 18.0 tok/s | 21.3 tok/s | 22.1 tok/s | 15.9 tok/s | 19.4 tok/s | 16.1 tok/s | 13.9 tok/s | **100% Lossless** |
| **2. + Stage 3B `DFlash 2-ZH` (NVFP4)** | **26.8 tok/s** (+11.2%) | **19.0 tok/s** (+5.6%) | **22.0 tok/s** (+3.3%) | **27.3 tok/s** (+23.5%) | 15.7 tok/s | **20.6 tok/s** (+6.2%) | **18.8 tok/s** (+16.8%) | **15.5 tok/s** (+11.5%) | **100% Lossless + saves 152 MiB VRAM!** |
| **3. Fast Spotless Champion** (`DFlash2-ZH` + `blend25` + `14k D+C LoRA` + `1380` slots + `w7` AVX-512) | **55.5 tok/s** (`rep=0.000`) | **54.2 tok/s** | **67.3 tok/s** (7 cities) | **60.8 tok/s** | **49.0 tok/s** | **58.3 tok/s** (PASS) | **40.3 tok/s** | **39.2 tok/s** | **8/8 SPOTLESS (`rep=0.000` on 6/8 tasks!)** |
| **4. Voltron Turbo** (`DFlash2-ZH` + `v3_blend_a20` + `14k D+C LoRA` + `rp5.5` + `1380` slots) | 77.6 tok/s* | **64.0 tok/s** | **65.9 tok/s** | **104.3 tok/s** (`rep=0.000`) | **59.9 tok/s** | **65.4 tok/s** (PASS) | **48.8 tok/s** | **41.1 tok/s** | **Breaks 100 tok/s clean on JSON; 64–66 tok/s on Code & Math!** |
| *5. Hardware Ceiling Probe (Pure 99.6%-hit Rank-16 ReMoE)* | *209.8 tok/s* | *90.7 tok/s* | *187.9 tok/s* | *105.3 tok/s* | *123.3 tok/s* | *90.1 tok/s* | *80.0 tok/s* | *72.3 tok/s* | *Disqualified (loops on long text; proves 6 GB GPU ceiling > 200 tok/s)* |

*\*Note: `v3_blend_a20 + rp5.5` is spotless on Code/JSON/Math/Chat/English (41–104 tok/s) and shows mild template reuse on 512-tok diary prose; for long Chinese writing use Tier 3 (`55.5 tok/s`, `rep=0.000`) or `v3_blend_a15 + rp4.5` (`45.9 tok/s`, `rep=0.000`, `struct 71.1 tok/s`).*

---

## Core Technical Innovations

1. **Bilingual + Code `DFlash 2` Speculative Distillation (`+19.1%` Lossless `E[len]` & `-152 MiB` VRAM)**
   - Fixed the default `qwen4-mtp.txt` draft vocabulary bug (contained only **9 CJK tokens** out of 24,000!) via [`scripts/build_draft_vocab.py`](scripts/build_draft_vocab.py).
   - Fine-tuned `RadixArk/Qwen4-35B-A3B-Dflash2` on 16,224 diverse Chinese/Code/JSON/English tokens with exact SGLang/SpecForge non-causal block attention + `DFlashGroupedConv` + `CandidateSelector` soft KL distillation.
   - Re-packed to `NVFP4_PLANES` via [`scripts/patch_dflash2_basalt.py`](scripts/patch_dflash2_basalt.py), shrinking `dflash2` from `549 MB → 421 MB` and unlocking **+180 extra expert cache slots** (`1,200 → 1,380`) on a 6 GB card.
2. **D + C Joint Optimization: Hardware-Aware ReMoE Router + Zero-Overhead `shared_expert` LoRA**
   - **D (Router Patch, 40 MiB BF16)**: Only `0.06%` of total parameters (`40 × [256, 2048]`), trained with measured per-layer RTX 3060 CPU-late latency weights, Top-8 Margin Loss, Layer-Barrier Loss, and within-hot-set KL locking. Applied in 1 second via [`scripts/patch_remoe_basalt.py`](scripts/patch_remoe_basalt.py) with bit-exact rollback.
   - **C (Residual Compensation LoRA, 19.7 MiB BF16)**: Rank-32 PEFT LoRA on all 40 layers' `mlp.shared_expert.{gate,up,down}_proj`, trained on 14,048 tokens to compensate cold experts skipped under `route-prior 7.5 + tail-skip 2` (`val relMSE -17.4%`). Natively merged into `dense_i8` at startup by `basalt.exe --lora` — **0 extra VRAM, 0.0 ms decode latency**.
3. **Exact-Slot Latency-Weighted Profiling & 8-Core AVX-512 Scheduling**
   - Interleaved exact-1,240-slot `.prof` tables (`profiles/remoe_v3_*.prof`, including dedicated General / Coding / Chinese pools) prevent deep-layer slot starvation on 6 GB VRAM.
   - Verified `basalt.exe` ships native `stq pair avx512 tables`; bumping `--pool-workers` from `5 → 7` utilizes all 8 physical AVX-512 cores on i7-11800H (`code +11%`, `python +14%`).
4. **Maho Engine Web Control Panel, 6-Tier Slider, Auto-Optimize & `pi` Pure+Web Mode (`panel/`, `pi-extensions/`, `benchmarks/`)**
   - Ready to plug directly into **`pi`**, **`dsh`**, OpenAI SDK, Anthropic SDK, or any agent CLI on `http://127.0.0.1:8000/v1`.
   - **6-Tier Quality ↔ Speed Slider** backed by a 10-point 5-domain 100-pt ablation ([ABLATION_REPORT.md](ABLATION_REPORT.md)): slide from **Tier 0 (`100/100 @ 22.4 tok/s`, 100% lossless)** → **Tier 3 (`85/100 @ 71.6 tok/s, peak 101.3 tok/s`)** → **Tier 5 (`60–104 tok/s` draft)**.
   - **6GB-First Runtime Guards**: Windows `HIGH_PRIORITY_CLASS` process scheduling for AVX-512 expert threads, tighter `--kv-resident 8192` (configurable `4096–20480`) to preserve hot expert slots on 128K context, optional CPU-only vision (`--vision cpu`) so vision encoders never steal 6 GB VRAM, and **⚡ One-Click Auto-Optimize (`/api/optimize`)** with automatic >3%-regression rollback.
   - **Standard Gate-28 Quality Suite** (`benchmarks/quality_gate28.py`): 28 deterministic auto-graded items (8 Math, 6 real-executed Python unit tests, 4 strict JSON, 4 Logic, 4 Knowledge, 2 SVG/Writing).
   - Real-time zero-buffering SSE streaming proxy, instant **Pure Mode** (`strip_system_prompt` / `strip_tools`), toggleable CoT thinking, and zero-dep `pi` `web_search` + `web_fetch` extension (`pi-extensions/web-tools.ts`).

---

## Quick Start

### 1. Prerequisites
- [Basalt-Ampere](https://github.com/jemo19/basalt) (Windows x64) + [`Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt`](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt)
- Python 3.10+ (standard library only for the Panel & hot-patchers; `numpy` for `.prof`/router blending)
- Download trained patches (`remoe_blend_a25.safetensors`, `remoe_v3_blend_a20.safetensors`, `remoe_v3_dc_rp_lora.safetensors`, `dflash2_zh_v3.tar`) from [**Releases v1.0.0**](https://github.com/zheznanohana/qwen4-35b-6gb-turbo/releases/tag/v1.0.0) into `profiles/`.

### 2. Optional: Hot-Patch Stage 3B Chinese+Code `DFlash 2` (100% Lossless, 2 seconds, reversible)
```bash
tar -xf dflash2_zh_v3.tar -C profiles/dflash2_zh_v3
python scripts/patch_dflash2_basalt.py profiles/dflash2_zh_v3 path/to/Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt
# Roll back bit-for-bit anytime:
python scripts/patch_dflash2_basalt.py --restore path/to/Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt
```

### 3. Launch the Web Control Panel & Connect to `dsh`
```bat
launchers\Start-Panel.cmd
```
Open `http://127.0.0.1:8000` -> click **Apply & Start Engine** -> copy your generated API key and plug straight into `dsh` or any OpenAI-compatible tool:
```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="sk-stq-your-generated-key"
export OPENAI_MODEL="Qwen4-35B-A3B"
```

---

## Repository Structure
- `panel/` — Zero-dependency Web Control Panel + OpenAI/Anthropic SSE API Gateway (`server.py`, `index.html`, `config.example.json`)
- `scripts/` — Surgical `.basalt` hot-patchers (`patch_remoe_basalt.py`, `patch_dflash2_basalt.py`), bilingual draft-vocab builder, hybrid profile/blend builder, automated benchmark & 9-task quality auditor
- `profiles/` — Pre-built bilingual draft vocabularies (`8k / 10k / 16k / 24k / tiered / code_8k`) and latency-weighted `.prof` expert tables (`all / code / zh`)
- `launchers/` — One-click Windows `.cmd` scripts (`Start-Panel.cmd`, `Start-STQ-Fast.cmd`, `Start-STQ-Turbo.cmd`, `Start-STQ-Lossless.cmd`, `Switch-Router.cmd`)
- `colab/` — Complete Colab L4 distillation recipe (Stage 3A/3B/3C)
- `REPORT_ZH.md` — Full Chinese A→G ablation report & hardware roofline analysis

## License
**Maho Engine（魔法引擎）** is licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (100% free for personal, academic, research, and non-commercial use). For commercial use or redistribution, see [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).  
Base model weights (`Qwen4-35B-A3B`, `DFlash 2`, `STQ-Basalt`) and upstream `Basalt-Ampere` remain subject to their respective upstream licenses.
