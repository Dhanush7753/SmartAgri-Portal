@echo off
setlocal
cd /d "%~dp0frontend"
if not exist "node_modules\vite" (
  echo Frontend dependencies missing. Run npm ci in the frontend folder.
  pause
  exit /b 1
)
call npm.cmd run dev
pause
