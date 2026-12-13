@echo off
setlocal
if exist "%~dp0runtime\python.exe" set "PATH=%~dp0runtime;%PATH%"
pushd "%~dp0" || exit /b 1
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
chcp 65001 >nul
if "%~1"=="" (
  python lab.py plan
  echo.
  echo 1. Probe       2. Benchmark       3. Probe + benchmark       4. Exit
  choice /C 1234 /N
  if errorlevel 4 goto end
  if errorlevel 3 goto both
  if errorlevel 2 goto bench
  python lab.py probe
  goto done
)
python lab.py %*
set "rc=%errorlevel%"
popd
exit /b %rc%
:both
python lab.py all
goto done
:bench
python lab.py bench
:done
pause
:end
popd
