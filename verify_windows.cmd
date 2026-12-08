@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
 echo ERROR: .venv not found. Run setup_windows.cmd first.
 pause
 exit /b 1
)
call .venv\Scripts\activate.bat
python -c "import fastapi, uvicorn, sqlalchemy, numpy, cv2; print('Web/database/image packages OK'); print('SQLAlchemy:', sqlalchemy.__version__)"
if errorlevel 1 goto :fail
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
if errorlevel 1 echo NOTE: PyTorch could not load. Rule-engine app may still work only if classifier import fallback succeeds; trained-model inference/training requires PyTorch.
python -m pytest -q
if errorlevel 1 goto :fail
echo Verification completed. Review pytest summary above.
pause
exit /b 0
:fail
echo Verification failed. Share the complete output; do not bypass Device Guard.
pause
exit /b 1
