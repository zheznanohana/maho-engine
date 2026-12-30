@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [Maho Engine 魔法引擎] 正在检查后台服务...
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %errorlevel% neq 0 (
    echo [Maho Engine] 正在后台启动控制面板与推理引擎...
    start "Maho Engine Backend" /min cmd /c "python -u \"%~dp0panel\server.py\" --autostart"
    timeout /t 3 /nobreak >nul
)
echo [Maho Engine] 正在打开一站式导航页与控制台...
start "" "%~dp000-魔法引擎导航.html"
start "" "http://127.0.0.1:8000"
