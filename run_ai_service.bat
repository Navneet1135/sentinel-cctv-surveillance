@echo off
title SentinelCCTV - Python AI Surveillance Service (Port 5000)
cd /d "%~dp0"

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) else if exist "..\cctv-final\python\venv\Scripts\activate.bat" (
    call "..\cctv-final\python\venv\Scripts\activate.bat"
)

echo Starting SentinelCCTV AI Surveillance Service (OpenCV, Mask, Sound, LRCN)...
cd python
python app.py
pause
