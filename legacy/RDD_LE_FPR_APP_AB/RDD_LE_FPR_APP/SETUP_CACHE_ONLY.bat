@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -m pip install -r requirements.txt pillow opencv-python
if errorlevel 1 goto fail
 echo Cache setup completed. Run RUN_APP.bat.
pause
exit /b 0
:fail
echo Setup failed. See the error above. Install Python 3.11 x64 first.
pause
exit /b 1
