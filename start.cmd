@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  py -3.13 -m venv .venv
  if errorlevel 1 python -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

echo Starting College Helpdesk Assistant at http://localhost:8501 ...
".venv\Scripts\python.exe" scripts\launch_windows.py %*

if errorlevel 1 pause
