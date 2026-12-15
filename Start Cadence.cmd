@echo off
setlocal
set NoDefaultCurrentDirectoryInExePath=1
cd /d "%~dp0"
if not exist ".venv\cadence-ready" (
  echo Setup has not finished. Running Setup.cmd.
  call "%~dp0Setup.cmd"
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" run.py
if errorlevel 1 pause