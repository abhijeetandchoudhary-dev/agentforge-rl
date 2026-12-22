@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first.
    pause
    exit /b 1
)

set "URL=http://127.0.0.1:8004"
echo Starting AgentForge RL Studio at %URL% ...
start "" /b ".venv\Scripts\python.exe" -c "import os, subprocess, time, webbrowser; time.sleep(2); c=[os.path.join(os.environ.get(k,''), 'BraveSoftware','Brave-Browser','Application','brave.exe') for k in ('ProgramFiles','LOCALAPPDATA')]; b=next((p for p in c if os.path.isfile(p)), None); subprocess.Popen([b, '%URL%']) if b else webbrowser.open('%URL%')"
".venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8004
