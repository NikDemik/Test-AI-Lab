@echo off
setlocal
cd /d "%~dp0"
start "" pythonw.exe -B -X utf8 "%~dp0launcher.py"
