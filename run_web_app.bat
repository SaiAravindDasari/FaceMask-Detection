@echo off
title Face Mask Detection — Web App
echo ===================================================
echo   Starting Face Mask Detection Web Application...
echo ===================================================
cd /d "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found at venv\
    echo Run: python -m venv venv ^&^& pip install -r requirements.txt
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
echo Starting server...
start /b python app.py

REM Wait for the server to be ready before opening the browser
echo Waiting for server to start...
:WAIT_LOOP
timeout /t 1 /nobreak >nul
python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" 2>nul
if errorlevel 1 goto WAIT_LOOP

echo Server is ready!
start http://localhost:5000
echo.
echo Press Ctrl+C to stop the server.
python app.py
pause
