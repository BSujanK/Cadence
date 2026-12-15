@echo off
setlocal
set NoDefaultCurrentDirectoryInExePath=1
cd /d "%~dp0"
if exist ".venv\cadence-ready" del ".venv\cadence-ready"
python -c "import sys; assert sys.version_info[:2]==(3,13) and sys.maxsize>2**32" 2>nul
if errorlevel 1 (
  echo Install 64-bit Python 3.13 and add python to PATH first.
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 exit /b 1
python -m pip --python .venv install --only-binary=:all: --require-hashes -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" provision.py
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" run.py --verify-only
if errorlevel 1 exit /b 1
echo ready> ".venv\cadence-ready"
if errorlevel 1 exit /b 1
echo Ready. Open Start Cadence.cmd