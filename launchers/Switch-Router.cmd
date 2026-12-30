@echo off
chcp 65001 >nul
cd /d E:\newmodel
echo === Qwen4-35B-A3B STQ 1-Second Router Switcher ===
echo   1) Original stock routers (100%% lossless)
echo   2) blend25 ReMoE router (Recommended: +15%% code speed, zero degradation)
echo   3) blend40 ReMoE router (Stronger VRAM routing)
echo   4) ultrasafe ReMoE router (KL=0.006)
echo   5) Stage 3C Rank-16 ReMoE router (if downloaded to profiles\remoe_v3)
set /p CH=Choose [1-5]: 
if "%CH%"=="1" python patch_remoe_basalt.py --restore
if "%CH%"=="2" python patch_remoe_basalt.py E:\newmodel\profiles\remoe\remoe_blend_a25.safetensors
if "%CH%"=="3" python patch_remoe_basalt.py E:\newmodel\profiles\remoe\remoe_blend_a40.safetensors
if "%CH%"=="4" python patch_remoe_basalt.py E:\newmodel\profiles\remoe\remoe_d_ultrasafe.safetensors
if "%CH%"=="5" python patch_remoe_basalt.py E:\newmodel\profiles\remoe_v3\remoe_v3_lr16_1240.safetensors
pause
