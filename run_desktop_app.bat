@echo off
title SentinelCCTV - SafeFace Desktop GUI (Paper Fig. 8, 10, 11)
cd /d "%~dp0"

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) else if exist "..\cctv-final\python\venv\Scripts\activate.bat" (
    call "..\cctv-final\python\venv\Scripts\activate.bat"
)

echo Launching SafeFace Desktop Application...
cd python
python safeface_gui.py
pause
