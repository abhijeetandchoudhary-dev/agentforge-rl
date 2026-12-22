@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating isolated Python virtual environment...
    python -m venv .venv
)

echo Installing CPU PyTorch and RL dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
".venv\Scripts\python.exe" -m pip install -r requirements.txt
echo Setup complete. Run run.bat to start AgentForge RL Studio on port 8004.
pause
