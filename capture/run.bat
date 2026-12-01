@echo off
rem Video Mocap - drag a video file onto this file (Windows)
cd /d "%~dp0"
if "%~1"=="" (
  echo Drag a video file onto this file.
  pause
  exit /b 1
)
if not exist venv\Scripts\python.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
venv\Scripts\python.exe mocap_extract.py "%~1" --preview %2 %3 %4 %5 %6
pause
