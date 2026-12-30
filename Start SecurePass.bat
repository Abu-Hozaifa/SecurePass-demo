@echo off
rem Double-click to open SecurePass in the browser. Close this window to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment .venv not found in this folder. See README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run dashboard.py --server.address localhost --server.showEmailPrompt false --browser.gatherUsageStats false
pause
