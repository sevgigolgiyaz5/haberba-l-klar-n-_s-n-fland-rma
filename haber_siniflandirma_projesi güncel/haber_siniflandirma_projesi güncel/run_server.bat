@echo off
setlocal
cd /d "%~dp0"

python -m pip install -r requirements.txt

:: Start Uvicorn in a new command window (so this .bat doesn't block)
start "Uvicorn" cmd /k python -m uvicorn server:app --host 127.0.0.1 --port 8000

:: Wait a moment for the server to start, then open the default browser
ping -n 2 127.0.0.1 >nul
start "" "http://127.0.0.1:8000"

endlocal

