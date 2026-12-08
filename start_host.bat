@echo off
setlocal
cd /d "%~dp0"
title scan host

tasklist /fi "imagename eq standalone_host.exe" | find /i "standalone_host.exe" >nul
if not errorlevel 1 (
  echo [i] host already running - close this window when done.
  pause >nul
  exit /b 0
)

if not exist "tools\standalone_host.exe" (
  echo [X] tools\standalone_host.exe missing - build it first:
  echo     tools\w64devkit\w64devkit\bin\gcc.exe -O2 -o tools\standalone_host.exe tools\standalone_host.c -lole32
  pause
  exit /b 1
)

if not exist "tools\standalone_out" mkdir "tools\standalone_out"

echo [i] host starting - press q (or Ctrl+C) to stop it.
echo.
"tools\standalone_host.exe" 0 "tools\standalone_out\host_live.ply" --drain inline

echo.
echo [i] host stopped.
pause
