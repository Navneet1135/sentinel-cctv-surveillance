@echo off
title SentinelCCTV - Setup (Django + AI Service)
echo ========================================================
echo   SentinelCCTV Setup (Django + Python AI Surveillance)
echo   Stack: Django Backend + HTML/CSS/JS + OpenCV + IEEE 2024
echo ========================================================
echo.

cd /d "%~dp0"

REM 1. Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH! Please install Python 3.10+.
    pause
    exit /b 1
)
echo [OK] Python found.

REM 2. Setup Virtual Environment
if not exist "venv\Scripts\activate.bat" (
    if exist "..\cctv-final\python\venv\Scripts\activate.bat" (
        echo [*] Using established venv...
        call "..\cctv-final\python\venv\Scripts\activate.bat"
    ) else (
        echo [*] Creating new virtual environment in .\venv...
        python -m venv venv
        call venv\Scripts\activate.bat
    )
) else (
    call venv\Scripts\activate.bat
)

REM 3. Install Requirements
echo [*] Installing all dependencies (Django, OpenCV, Flask, NumPy, TensorFlow, Scikit-Learn)...
pip install -r backend\requirements.txt

REM 4. Run Django Migrations & Setup Admin
echo [*] Initializing Django Database & Tables...
cd backend
python manage.py migrate
python create_admin.py
python register_models.py
cd ..

echo.
echo ========================================================
echo   [SUCCESS] Setup Completed!
echo   Default Admin Login: admin@cctv.local / admin123
echo   Now run: run_all.bat
echo ========================================================
pause
