@echo off
chcp 65001 >nul 2>&1
REM 入口：调用 Python launcher，避免编码问题

cd /d "C:\Users\MR\Desktop\论文\01_新框架"
C:\Users\MR\anaconda3\python.exe launch_s3.py
pause
