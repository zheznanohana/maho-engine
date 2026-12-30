@echo off
chcp 65001 >nul
cd /d E:\newmodel
echo [STQ Lossless] Restoring original routers (100%% lossless + Stage 3B DFlash2-ZH NVFP4)...
python patch_remoe_basalt.py --restore
if errorlevel 1 pause & exit /b 1

set BASALT=E:\newmodel\engine\basalt\basalt-v0.11.0-ampere.4-windows-x64\bin\basalt.exe
set PY=E:\newmodel\engine\basalt\basalt-v0.11.0-ampere.4-windows-x64\.venv\Scripts\python.exe
set PACK=E:\newmodel\models\Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt

echo [STQ Lossless] Starting Qwen4-35B-A3B on http://127.0.0.1:18080/v1 (8-core AVX-512 + 1380 slots + DFlash2-ZH)...
"%BASALT%" serve "%PACK%" ^
  --python "%PY%" ^
  --alias Qwen4-35B-A3B ^
  --host 127.0.0.1 --port 18080 ^
  --gpu 0 --max-context 8192 --kv int8 ^
  --vram-reserve-mib 384 --ram-reserve-mib 1536 --resident-budget-gib 1 ^
  --expert-cache 1380 --pool-workers 7 --ple-io direct --ple-row-cache 32768 ^
  --drafter dflash2 --spec 8 ^
  --draft-vocab E:\newmodel\profiles\draft_vocab_zh_en_16k.bin ^
  --expert-profile E:\newmodel\profiles\remoe_v3\remoe_v3_all_1240.prof ^
  --adapt-every 1 --adapt-swaps 32
pause
