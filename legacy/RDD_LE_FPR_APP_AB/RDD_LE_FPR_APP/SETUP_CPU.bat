@echo off
cd /d "%~dp0"
chcp 65001 >nul
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt pillow opencv-python
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install ultralytics==8.4.212
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip check
if errorlevel 1 goto fail
 echo Setup completed. Run RUN_APP.bat.
pause
exit /b 0
:fail
echo Setup failed. See the error above. Use the original compatible Ultralytics environment or run SETUP_CACHE_ONLY.bat for offline verification.
pause
exit /b 1
