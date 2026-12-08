@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
 echo ERROR: Run setup_windows.cmd first.
 pause
 exit /b 1
)
call .venv\Scripts\activate.bat
if not exist .env copy .env.example .env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
