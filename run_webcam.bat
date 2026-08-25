@echo off
title Face Mask Detection — Desktop Webcam Detector
echo ===================================================
echo   Starting OpenCV Live Webcam Detector...
echo   (Press 'q' or 'ESC' in the camera window to exit)
echo ===================================================
cd /d "%~dp0"
call venv\Scripts\activate.bat
python detect_realtime.py
pause
