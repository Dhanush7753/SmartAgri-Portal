@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python virtual environment not found. Follow the README setup steps.
  pause
  exit /b 1
)
if not exist "backend\models\yield_general\metadata.json" (
  echo Trained model artifacts not found. Run the three machine_learning scripts first.
  pause
  exit /b 1
)
cd backend
"%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
