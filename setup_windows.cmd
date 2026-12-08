@echo off
setlocal
cd /d "%~dp0"
echo ==============================================
echo DermAI Windows setup - Python 3.11
echo ==============================================
py -3.11 --version
if errorlevel 1 (
  echo ERROR: Python 3.11 was not found. Install Python 3.11 and retry.
  pause
  exit /b 1
)
if not exist .venv py -3.11 -m venv .venv
if errorlevel 1 goto :fail
call .venv\Scripts\activate.bat
if errorlevel 1 goto :fail
python -m pip --version
if errorlevel 1 goto :fail
REM Install SQLAlchemy without its optional compiled C extension.
set DISABLE_SQLALCHEMY_CEXT=1
python -m pip install --no-cache-dir --no-binary=sqlalchemy --force-reinstall "sqlalchemy>=2.0"
if errorlevel 1 goto :fail
python -m pip install --no-cache-dir -r requirements-windows.txt
if errorlevel 1 goto :fail
if not exist .env copy .env.example .env
if errorlevel 1 goto :fail
echo.
echo Setup commands completed. Run verify_windows.cmd next.
pause
exit /b 0
:fail
echo.
echo SETUP FAILED. Do not disable Windows security. Save this CMD output and share it for diagnosis.
pause
exit /b 1
