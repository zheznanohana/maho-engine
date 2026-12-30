@echo off
chcp 65001 >nul
cd /d E:\newmodel
echo [STQ Voltron Turbo — Peak 104.3 tok/s] Applying Stage 3C v3_blend_a20 router...
python patch_remoe_basalt.py E:\newmodel\profiles\remoe_v3\remoe_v3_blend_a20.safetensors
if errorlevel 1 pause & exit /b 1

set BASALT=E:\newmodel\engine\basalt\basalt-v0.11.0-ampere.4-windows-x64\bin\basalt.exe
set PY=E:\newmodel\engine\basalt\basalt-v0.11.0-ampere.4-windows-x64\.venv\Scripts\python.exe
set PACK=E:\newmodel\models\Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt

echo [STQ Voltron Turbo] Starting Qwen4-35B-A3B on http://127.0.0.1:18080/v1 (DFlash2-ZH + v3a20 + 14k D+C LoRA + 1380 slots + 8-core AVX-512)...
"%BASALT%" serve "%PACK%" ^
  --python "%PY%" ^
  --alias Qwen4-35B-A3B ^
  --host 127.0.0.1 --port 18080 ^
  --gpu 0 --max-context 4096 --kv int8 ^
  --vram-reserve-mib 384 --ram-reserve-mib 1536 --resident-budget-gib 1 ^
  --expert-cache 1380 --pool-workers 7 --ple-io direct --ple-row-cache 32768 ^
  --drafter dflash2 --spec 8 ^
  --draft-vocab E:\newmodel\profiles\draft_vocab_zh_en_16k.bin ^
  --expert-profile E:\newmodel\profiles\remoe_v3\remoe_v3_all_1240.prof ^
  --lora E:\newmodel\profiles\remoe_v3\lora_s100\adapter_model.safetensors ^
  --route-prior 5.5 --route-tail-skip 2 --relaxed-drafting 0.45 ^
  --adapt-every 1 --adapt-swaps 32
pause
