@echo off
title DermAI Server Launcher
cd /d "%~dp0"
echo ========================================
echo     DermAI - Starting Servers...
echo ========================================
echo.

set PYTHON_CMD=C:\Users\MUTHUK~1\AppData\Local\Programs\Python\Python314\python.exe
if not exist "%PYTHON_CMD%" (
    set PYTHON_CMD=python
)

echo [1/2] Starting Backend on port 8000...
start "DermAI Backend" cmd /k %PYTHON_CMD% -m uvicorn backend.app.main:app --port 8000 --reload

echo Waiting 5 seconds for backend...
ping -n 6 127.0.0.1 > nul

echo [2/2] Starting Frontend on port 5173...
cd /d "%~dp0frontend"
start "DermAI Frontend" cmd /k npm run dev
cd /d "%~dp0"

echo Waiting 5 seconds for frontend...
ping -n 6 127.0.0.1 > nul

echo Opening browser at http://localhost:5173 ...
start "" "http://localhost:5173"

echo.
echo ========================================
echo  DermAI is running!
echo  App:  http://localhost:5173
echo  API:  http://localhost:8000/docs
echo ========================================
echo.
echo Doctor:  doctor@dermai.org  / doctor123
echo Patient: patient@dermai.org / patient123
echo.
pause
