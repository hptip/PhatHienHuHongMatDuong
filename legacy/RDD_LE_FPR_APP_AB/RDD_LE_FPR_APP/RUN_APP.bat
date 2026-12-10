@echo off
cd /d "%~dp0"
chcp 65001 >nul
if not exist .venv\Scripts\python.exe (
 echo Run SETUP_CPU.bat or SETUP_CACHE_ONLY.bat first.
 pause
 exit /b 1
)
.venv\Scripts\python.exe app.py
pause
