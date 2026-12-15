@echo off
setlocal
cd /d "%~dp0"
python -c "import sys; assert sys.version_info[:2]==(3,13) and sys.maxsize>2**32" 2>nul
if errorlevel 1 (
  echo Install 64-bit Python 3.13 and add python to PATH first.
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if errorlevel 1 exit /b 1
python -m pip --python .venv install --only-binary=:all: -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" provision.py
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" run.py --verify-only
if errorlevel 1 exit /b 1
echo Ready. Open Start Cadence.cmd