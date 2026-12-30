@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"

echo [STQ Panel] Starting Qwen4-35B-A3B STQ Basalt Control Panel ^& API Gateway...
echo [STQ Panel] Web UI: http://127.0.0.1:8000
echo [STQ Panel] OpenAI Base URL: http://127.0.0.1:8000/v1
echo.

:: Open browser shortly after server starts listening
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"

python -u "%~dp0panel\server.py" %*
set "rc=%errorlevel%"
if not "%rc%"=="0" (
    echo.
    echo [STQ Panel] Server exited with code %rc%.
    pause
)
exit /b %rc%
