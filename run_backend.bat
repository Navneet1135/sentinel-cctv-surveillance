@echo off
title SentinelCCTV - Django Backend (Port 8000)
cd /d "%~dp0"

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) else if exist "..\cctv-final\python\venv\Scripts\activate.bat" (
    call "..\cctv-final\python\venv\Scripts\activate.bat"
)

echo Starting SentinelCCTV Django Backend on http://127.0.0.1:8000...
cd backend
python manage.py runserver 127.0.0.1:8000
pause
