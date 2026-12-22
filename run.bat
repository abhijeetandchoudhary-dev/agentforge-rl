@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first.
    pause
    exit /b 1
)

set URL=http://127.0.0.1:8004
echo Starting AgentForge RL Studio at %URL% ...
start "" /b cmd /c "timeout /t 2 >nul & (if exist \"%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe\" (start \"\" \"%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe\" %URL%) else (start \"\" %URL%))"
".venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8004
