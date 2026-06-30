@echo off
chcp 65001 >nul

set SCRIPT_DIR=%~dp0
set PYTHON=C:\Users\MR\anaconda3\python.exe
set LAUNCHER=%SCRIPT_DIR%launch_s3.py

%PYTHON% "%LAUNCHER%"

pause
