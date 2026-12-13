@echo off
setlocal
if exist "%~dp0runtime\pythonw.exe" set "PATH=%~dp0runtime;%PATH%"
cd /d "%~dp0"
start "" pythonw.exe -B -X utf8 "%~dp0launcher.py"
