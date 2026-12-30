@echo off
chcp 65001 >nul
set PI_OFFLINE=1
echo [pi Pure Mode] Direct local Qwen4-35B-A3B (Zero System Prompt / Zero Tools / Zero CLIProxyAPI)
echo [Tip] Press Shift+Tab inside pi anytime to toggle CoT Thinking (off / low / medium / high).
"C:\nvm4w\nodejs\pi.cmd" --offline --provider local-qwen4 --model Qwen4-35B-A3B --no-tools --no-skills --no-context-files --no-extensions --no-prompt-templates %*
