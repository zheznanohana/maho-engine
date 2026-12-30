# Colab L4 Distillation Recipe (ReMoE + D+C Shared Expert LoRA + Bilingual DFlash 2)

This guide documents the exact 3-stage pipeline trained on a single **Google Colab L4 (24 GB VRAM, 52 GB RAM)** using `Qwen/Qwen4-35B-A3B-FP8` (57 GiB) and `RadixArk/Qwen4-35B-A3B-Dflash2` (0.8 GiB) with `transformers >= 5.28.0.dev0`.

## Key Engineering Tricks on Single 24 GB L4
1. **PLE CPU Isolation**: `layers[1].ple.ple_embedding` is ~19 GiB. Lock ONLY `model.language_model.layers.1.ple.ple_embedding` on `cpu` (wrapping its forward to move indices/outputs cleanly), place `layers[0..14]` on `cuda:0`, `layers[15..39]` on `cpu`, and `visual` on `disk` (`offload_buffers=True`).
2. **Exact DFlash 2 Feature Capture (`target_layer_ids = [19, 23, 27, 31, 35]`)**: Capture the 4-stream hyper-connection inputs of `layers[20, 24, 28, 32, 36]` (`[B, T, 8192]`) and mix each via its `attn_hyper_connection` (`Qwen4MoeTextGatedResidual` with Gemma-style `1 + weight` groupwise RMSNorm) to `[B, T, 2048]`, concatenating to `[B, T, 10240]`.
3. **128×128 Block FP8 Dequantization**: Dequantize FP8 routed experts layer-by-layer on GPU (`w.float() * repeat_interleave(scale_inv, 128)`) and precompute `H_out` (`[N, K_l, 2048]` BF16) once per layer — all 40 layers finish in **82 seconds**!

## Stage 3A — 16,224-Token Diverse Activation Collection
- 120 sequences (`70 ZH`, `25 Code`, `15 JSON`, `10 EN`; 104 train / 16 held-out val; 76 chat-templated + 44 raw/prose).
- Saves `x_{00..39}.pt`, `y_{00..39}.pt`, `routes.npy`, `tap_mixed.pt`, `final_hidden.pt`, `token_ids.pt`, `teacher_top1.pt` (~5.4 GB total).

## Stage 3B — Bilingual + Code `DFlash 2` Drafter Distillation (**100% Lossless Speedup**)
- Exact SGLang/SpecForge forward pass: `ctx_end = p + 1`, non-causal 8-token block attention, dynamic 2-tap `DFlashGroupedConv` (`attention_conv`, `mlp_conv`), `q_norm`/`k_norm`, NeoX RoPE, and bilinear `CandidateSelector`.
- Loss: `0.55 * CE(draft, teacher_top1) + 0.45 * KL_top32(teacher || draft) + 0.25 * Selector_CE`, weighted across positions `+1..+7`.
- Held-out validation result (Epoch 0 → Epoch 1):
  - **ALL (240 blocks)**: Selector `E[len]` **`1.721 → 2.050` (+19.1%)**
  - **ZH (150 blocks)**: **`1.127 → 1.320` (+17.1%)**
  - **CODE (60 blocks)**: **`2.667 → 2.900` (+8.7%)**
  - **JSON (30 blocks)**: **`2.800 → 4.000` (+42.9%, top-1 `51.4% → 70.5%`)**
- Bonus: Re-packing via Basalt's `dflash2_attach.py` quantizes projections to `NVFP4_PLANES`, shrinking the section from `549 MB → 421 MB` and freeing **~152 MiB VRAM** (+180 extra expert slots on a 6 GB GPU!).

## Stage 3C — Hardware-Aware Rank-16 ReMoE + Route-Prior-Matched D+C `shared_expert` LoRA
- **Hardware Latency Vector** (measured per-layer `CPU-late` wait on RTX 3060 6GB, µs):
  ```python
  T_LAYER_US = [
      991.5, 849.0, 832.6, 583.0, 747.8, 723.2, 691.9, 607.5, 826.6, 696.6,
      689.0, 746.7, 717.9, 929.8, 1073.8, 481.6, 581.1, 520.4, 838.7, 379.6,
      372.0, 560.0, 713.7, 604.8, 320.5, 588.0, 676.0, 472.4, 408.3, 467.7,
      464.8, 493.1, 440.3, 434.0, 435.9, 367.5, 495.3, 327.4, 403.7, 415.5,
  ]
  ```
- **Dynamic Slot Allocation**: 1,240 slots allocated across 40 layers proportional to `T_LAYER_US^0.40 * entropy^0.65`, interleaved by normalized intra-layer rank so truncation never starves deep layers.
- **Router Distillation (D)**: Rank-16 update `W_orig + B @ A` with within-hot-set KL locking (`6.0 * KL_hot`), global KL, latency-weighted Top-8 Margin Loss (`softplus((z_cold_max - z_hot_8th + δ)/τ)`), and concave Layer-Barrier Loss (`1 - exp(-β m_cold)`). Held-out val: `hit 37.4% → 99.6%`, `zero_cpu_layers 0.8% → 97.1%`, `hot_kl = 0.0009`.
- **D+C Residual Compensation LoRA**: Rank-32 BF16 PEFT LoRA on all 40 layers' `mlp.shared_expert.{gate,up,down}_proj`, trained to predict `y_orig - y_rp_routed` under simulated `route-prior 7.5 + tail-skip 2`. Held-out val `relMSE 0.5240 → 0.4329` (-17.4%). Merged natively into `dense_i8` at startup by `basalt.exe --lora` (**0 extra VRAM, 0.0 ms decode overhead**).
- **Critical Empirical Finding**: At 6 GB VRAM (only ~12% of 10,240 experts resident), forcing router hit rate >94% degrades long-form fluency regardless of regularization; blending **15–25%** ReMoE router + **100%** 14k-token D+C LoRA + Stage 3B `DFlash 2-ZH` hits the clean Pareto sweet spot (`55–94 tok/s`, zero repetition).
