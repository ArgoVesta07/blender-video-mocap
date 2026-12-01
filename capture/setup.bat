@echo off
rem Video Mocap - one-time setup (Windows)
cd /d "%~dp0"
echo Creating Python environment...
where py >nul 2>nul && (py -3 -m venv venv) || (python -m venv venv)
if not exist venv\Scripts\python.exe (
  echo Python was not found. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation.
  pause
  exit /b 1
)
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
echo Setup finished. Drag a video file onto run.bat
pause
