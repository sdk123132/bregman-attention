@echo off
chcp 65001 >nul 2>&1
REM S3 1000-step 快速运行 — 自动续传后台脚本
REM 双击运行，窗口保持打开，完成后自动停止

cd /d "C:\Users\MR\Desktop\论文\01_新框架"
set PYTHONPATH=C:\Users\MR\Desktop\论文\01_新框架
set HF_HUB_OFFLINE=1
set ANACONDA_PYTHON=C:\Users\MR\anaconda3\python.exe

:loop
%ANACONDA_PYTHON% bregman_attn\scripts\run_s3_resumable.py --out-dir checkpoints --max-time 250
if %errorlevel% neq 0 (
    echo Batch failed with error %errorlevel%, retrying in 5 seconds...
    timeout /t 5 /nobreak >nul
    goto loop
)

REM Check if complete
%ANACONDA_PYTHON% -c "import os; ck = 'checkpoints/s3_step_1000.pt'; print('COMPLETE' if os.path.exists(ck) else 'PARTIAL')" > _tmp_status.txt
set /p STATUS=< _tmp_status.txt
del _tmp_status.txt

if "%STATUS%"=="COMPLETE" (
    echo === S3 1000-STEP COMPLETE ===
    %ANACONDA_PYTHON% -c "
import json, os
rp = 'checkpoints/s3_quick_results.json'
if os.path.exists(rp):
    with open(rp) as f: r = json.load(f)
    print('Step-0 loss: %.4f' % r['losses'][0])
    print('Final loss: %.4f' % r['losses'][-1])
    print('Min loss: %.4f at step %d' % (min(r['losses']), r['losses'].index(min(r['losses']))))
    print('Max grad_norm: %.4f' % max(r['grad_norms']))
    print('Val PPLs:', r.get('val_ppls', []))
"
    pause
    exit /b 0
)

echo Batch complete but not at 1000 yet, continuing...
timeout /t 2 /nobreak >nul
goto loop
