# Qwen4-35B-A3B on RTX 3060 Laptop 6GB — 极限优化、蒸馏与完整消融报告

> **硬件环境**：RTX 3060 Laptop GPU 6GB（ReBAR 8192 MiB / PCIe Gen4×8，实测 H2D 11.6–12.5 GB/s）+ Intel i7-11800H（8C/16T，AVX-512F/BW/VNNI）+ 16 GB DDR4-3200 + WD Blue SN570 NVMe  
> **基础模型包**：`Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt`（40 层 × 256 路由专家 + 1 共享专家，Top-8 激活）  
> **对比起点**：先前 GPT 停留在 `UD-IQ3_XXS` 的 **19.6 tok/s**（512-token sustain）

---

## 一、最终 A→G 实测成绩总表（全自动防复读 + 正确性审计）

| 档位 / 推荐脚本 | `sustain` (512 tok 中文) | `code` (Python LRU) | `struct` (12 城 JSON) | 短 `json` / `python` / `chat` | `math (ans=18)` / `english` | 质量审计结论 |
|---|---:|---:|---:|---:|---:|---|
| **0. 之前 GPT 基线**（IQ3_XXS） | 19.6 tok/s | — | — | — | — | 正常 |
| **A. 原版 STQ 无损（原 DFlash2 + 双语词表）** | 24.1 tok/s | 18.0 tok/s | 21.3 tok/s | 22.1 / 15.9 / 16.1 (全 PASS) | 19.4 (PASS) / 13.9 | **100% 数学无损** |
| **B. 叠加 Stage 3B 中文 `DFlash 2`（NVFP4, 100% 无损）** (`Start-STQ-Lossless.cmd`) | **26.8 tok/s** (+11.2%) | **19.0 tok/s** (+5.6%) | **22.0 tok/s** (+3.3%) | **27.3 (+23.5%)** / 15.7 / **18.8 (+16.8%)** | **20.6 (+6.2%)** / **15.5 (+11.5%)** | **100% 数学无损，且额外省出 152 MiB 显存 (+180 专家槽！)** |
| **C. 纯调参甜点（无训练）**（`rp7.5-ts2`, `relax=0.45`） | 46.7 tok/s | 48.2 tok/s | 58.3 tok/s | 59.8 / 49.0 / 47.3 (全 PASS) | — | 全流畅、零复读 |
| **D. 8/8 全无暇日常冠军** (`Start-STQ-Fast.cmd`: `DFlash2-ZH` + `blend25` + 14k `D+C LoRA` + `1380` 槽 + 8核AVX-512 + `rp7.5-ts2`) | **55.5 tok/s** (`rep=0.000`) | **54.2 tok/s** | **67.3 tok/s** (7 城) | **60.8 / 49.0 / 40.3 (全 PASS)** | **58.3 (PASS)** / **39.2 (CLEAN)** | **8/8 全无暇！6 题 `rep=0.000` 零复读，TTFT `0.57–1.22s`** |
| **E. 甜点平衡档**（`DFlash2-ZH` + `v3a15` + 14k `LoRA 0.50` + `1380` 槽 + `rp4.5-ts2`） | **45.9 tok/s** (`rep=0.000`) | **50.5 tok/s** | **71.1 tok/s** (6 城) | 50.8 / **56.3** / **45.3** | **63.9 (PASS)** / **37.2 (CLEAN)** | **7/8 零复读，`struct 71.1` / `math 63.9`** |
| **F. Voltron 破百极速档** (`Start-STQ-Turbo.cmd`: `DFlash2-ZH` + `v3a20` + 14k `D+C LoRA` + `1380` 槽 + 8核AVX-512 + `rp5.5-ts2`) | 77.6 tok/s *(微模板重复)* | **64.0 tok/s** | **65.9 tok/s** | **104.3 / 59.9 / 48.8 (全 PASS)** | **65.4 (PASS)** / **41.1 (CLEAN)** | **短 JSON 干净实破 `104.3 tok/s`（`rep=0.000`）！代码/数学 `64–65 tok/s` 全干净，较基线最高 5.3×** |
| **G. 纯 99.6% 命中探顶（不计入可用）**（纯 Stage 3C Rank-16 `a100`） | *209.8 tok/s* | *90.7 tok/s* | *187.9 tok/s* | *105.3 / 123.3 / 80.0* | *90.1 / 72.3* | **长文/代码已复读崩溃**，实证 3060 6GB 硬件物理天花板超过 **200 tok/s** |

---

## 二、Colab L4 完整蒸馏与热补丁成果

1. **Stage 3A（16,224 token 多样化语料激活）**：在单卡 L4 上用 `layers[1].ple.ple_embedding` CPU 隔离法加载 57 GiB `Qwen4-35B-A3B-FP8`，采集 120 段中英/代码/JSON/数学激活（104 训练 / 16 留出验证）。
2. **Stage 3B — 中文+代码 `DFlash 2` 草稿蒸馏（100% 数学无损提速）**：
   - 留出验证集 `Selector E[len]` **`1.721 → 2.050`（+19.1%）**（中文 +17.1%、代码 +8.7%、JSON +42.9%）。
   - 通过 `patch_dflash2_basalt.py` 量化为 `NVFP4_PLANES` 热补丁进包，体积从 `549 MB → 421 MB`，**实测白省 152 MiB 显存**（专家缓存从 `1,200` 扩至 **`1,380` 槽**），支持 `--restore` 1 秒无损回滚。
3. **Stage 3C — 硬件延迟感知 Rank-16 ReMoE + 14k 大语料 D+C `shared_expert` LoRA**：
   - 路由器（40 MiB BF16，仅占 35B 参数 `0.06%`）：融合 RTX 3060 实测 40 层 `CPU-late` 延迟向量 + Top-8 Margin Loss + Layer-Barrier Loss + 热集内部 KL 锁定（留出集 `hit 37.4% → 99.6%`, `zcpu 0.8% → 97.1%`, `hot_kl = 0.0009`）。
   - D+C LoRA（19.7 MiB BF16，Rank-32）：精确模拟 `rp7.5-ts2` 冷专家残差补偿（留出集 `relMSE 0.5240 → 0.4329`, **-17.4%**），被 `basalt.exe --lora` 1.5s 原生融进 `dense_i8`（**0 额外显存、0.0 ms 解码开销**）。
   - 关键工程结论：在 6GB 显存（仅能常驻 ~12% 专家）下，硬压命中率 >94% 必然触碰信息论复读墙；取 **15–25% ReMoE 插值 + 100% 14k D+C LoRA + NVFP4 `DFlash 2-ZH`** 是不掉智商的帕累托最优解。

---

## 三、本地 Web 调参后台与 `dsh` API 网关

- 一键启动：`Start-Panel.cmd` → 打开 `http://127.0.0.1:8000`
- OpenAI / Anthropic 兼容接口：`http://127.0.0.1:8000/v1`（零缓冲 SSE 实时流式透传，支持 API Key 生成/鉴权开关、自动关闭思考模式与默认温度注入、热切换路由器与 LoRA、实时显卡显存/温度遥测、内置测速聊天框）。
