@echo off
chcp 65001 >nul
set PI_OFFLINE=1
echo [pi Pure + Web Mode] Local Qwen4-35B-A3B (Zero System Prompt + web_search / web_fetch)
echo [Tip] Type /thinking or press Shift+Tab to toggle CoT; Ctrl+T folds/unfolds CoT.
"C:\nvm4w\nodejs\pi.cmd" --offline --provider local-qwen4 --model Qwen4-35B-A3B --no-builtin-tools --no-skills --no-context-files --no-extensions --no-prompt-templates -e "%~dp0pi-extensions\web-tools.ts" %*
