@echo off
setlocal
cd /d "%~dp0"
title scan relay

netstat -ano | find ":8080" | find "LISTENING" >nul
if not errorlevel 1 (
  echo [i] relay already running on :8080
  echo     close this window when done.
  pause >nul
  exit /b 0
)

if not exist ".venv\Scripts\python.exe" (
  echo [X] .venv not found - create it first:
  echo     python -m venv .venv
  echo     .venv\Scripts\python -m pip install -r requirements.txt
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -c "import numpy, websockets" >nul 2>&1
if errorlevel 1 (
  echo [i] installing relay dependencies into .venv...
  ".venv\Scripts\python.exe" -m pip install --quiet numpy websockets pillow
  if errorlevel 1 (
    echo [X] dependency install failed
    pause
    exit /b 1
  )
)

echo [i] relay starting - Ctrl+C or close this window to stop it.
echo.
".venv\Scripts\python.exe" -u "tools\cloud_relay.py"

echo.
echo [i] relay stopped.
pause
