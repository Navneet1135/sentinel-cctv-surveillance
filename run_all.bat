@echo off
title SentinelCCTV - All-in-One Launcher (Django + AI Service)
echo ========================================================
echo   Starting SentinelCCTV Surveillance Platform...
echo   1. AI Service (Port 5000)
echo   2. Django Web Platform (Port 8000)
echo ========================================================
echo.

cd /d "%~dp0"

REM Start AI Service in a separate console window
start "Sentinel AI Service" run_ai_service.bat

REM Wait 3 seconds for AI service to initialize
timeout /t 3 /nobreak >nul

REM Open Browser to Django Dashboard
start http://127.0.0.1:8000/

REM Start Django Backend in current window
call run_backend.bat
