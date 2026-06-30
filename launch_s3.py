import subprocess
import sys
import os
import time

PROJECT = r"C:\Users\MR\Desktop\论文\01_新框架"
PYTHON = r"C:\Users\MR\anaconda3\python.exe"
SCRIPT = os.path.join(PROJECT, "bregman_attn", "scripts", "run_s3_resumable.py")
LOG = os.path.join(PROJECT, "report", "s3_train_log.txt")
CKPT_1000 = os.path.join(PROJECT, "checkpoints", "s3_step_1000.pt")

os.makedirs(os.path.join(PROJECT, "report"), exist_ok=True)

env = os.environ.copy()
env["PYTHONPATH"] = PROJECT
env["HF_HUB_OFFLINE"] = "1"
env["HF_DATASETS_OFFLINE"] = "1"
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONIOENCODING"] = "utf-8"


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}\n"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="")


log("=" * 60)
log("S3 Launcher started")
log("=" * 60)

batch = 0
while True:
    batch += 1
    log(f"Batch {batch} starting...")

    proc = subprocess.Popen(
        [PYTHON, SCRIPT, "--out-dir", "checkpoints", "--max-time", "260"],
        cwd=PROJECT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    # Stream output to log file in real time
    with open(LOG, "a", encoding="utf-8") as f:
        for line in proc.stdout:
            f.write(line)
            f.flush()
            print(line, end="", flush=True)

    proc.wait()
    rc = proc.returncode

    if rc != 0:
        log(f"Batch {batch} failed with code {rc}, retrying in 5s...")
        time.sleep(5)
        continue

    log(f"Batch {batch} finished successfully.")

    if os.path.exists(CKPT_1000):
        log("=" * 60)
        log("S3 1000-STEP COMPLETE")
        log("=" * 60)
        break

    log(f"Not complete yet, continuing in 2s...")
    time.sleep(2)

# Print summary
log("Training finished. Check checkpoints/s3_results.json for data.")
