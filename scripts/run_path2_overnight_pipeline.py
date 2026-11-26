#!/usr/bin/env python
"""Path-2 overnight pipeline: finish C2 train -> C2 eval -> C4 -> C3.

Safe to re-run: C2 train skips existing checkpoints.
Logs to results/path2/logs/pipeline.log
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG_DIR = ROOT / "results" / "path2" / "logs"
CKPT_DIR = ROOT / "results" / "path2" / "checkpoints"
TARGET_CKPTS = 60  # 2 drivers x 3 algos x 10 seeds


def log(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC] {msg}"
    print(line, flush=True)
    with (LOG_DIR / "pipeline.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_step(name: str, args: list[str]) -> int:
    py = str(VENV_PY if VENV_PY.exists() else sys.executable)
    cmd = [py, *args]
    log(f"START {name}: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=(LOG_DIR / f"{name}.log").open("a", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    dt = (time.time() - t0) / 3600.0
    log(f"END {name}: exit={proc.returncode} elapsed_h={dt:.2f}")
    return int(proc.returncode)


def ckpt_count() -> int:
    if not CKPT_DIR.exists():
        return 0
    return len(list(CKPT_DIR.glob("*.pt")))


def wait_for_pid(pid: int, poll_s: float = 60.0) -> None:
    """Wait until Windows process exits (no-op if already gone)."""
    log(f"Waiting for existing PID {pid} to finish (if still running)...")
    while True:
        # tasklist returns 0 even when not found on some systems; check via OpenProcess-like
        r = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
        )
        out = (r.stdout or "") + (r.stderr or "")
        if str(pid) not in out or "No tasks" in out:
            log(f"PID {pid} not running.")
            return
        log(f"PID {pid} still alive; ckpts={ckpt_count()}/{TARGET_CKPTS}; sleep {poll_s:.0f}s")
        time.sleep(poll_s)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wait-pid",
        type=int,
        default=None,
        help="Optional PID of an already-running C2 train job to wait for first",
    )
    parser.add_argument("--skip-c3", action="store_true")
    parser.add_argument(
        "--c4-skip-dr-matrix",
        action="store_true",
        default=True,
        help="Skip hybrid vs price_only matrix in C4 (default True for overnight)",
    )
    parser.add_argument("--c4-full-dr-matrix", action="store_true")
    args = parser.parse_args()
    skip_dr = not args.c4_full_dr_matrix

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log("=== Path-2 overnight pipeline begin ===")
    log(f"ckpts at start: {ckpt_count()}/{TARGET_CKPTS}")

    if args.wait_pid:
        wait_for_pid(args.wait_pid)

    # C2 train until 60 checkpoints (resumable)
    while ckpt_count() < TARGET_CKPTS:
        n = ckpt_count()
        log(f"C2 train-only needed (have {n}/{TARGET_CKPTS})")
        rc = run_step("c2_train", ["scripts/run_path2_c2_cross_driver.py", "--train-only"])
        if rc != 0:
            log(f"C2 train failed rc={rc}; retry once after 120s")
            time.sleep(120)
            rc = run_step("c2_train_retry", ["scripts/run_path2_c2_cross_driver.py", "--train-only"])
            if rc != 0:
                log("C2 train failed twice; abort pipeline")
                return rc
        if ckpt_count() <= n:
            log("C2 train made no new checkpoints; abort to avoid loop")
            return 2

    log(f"C2 train complete: {ckpt_count()} checkpoints")

    # C2 eval
    rc = run_step("c2_eval", ["scripts/run_path2_c2_cross_driver.py", "--eval-only"])
    if rc != 0:
        log("C2 eval failed; continuing to C4 anyway after note")
    else:
        log("C2 eval OK")

    # C4
    c4_args = ["scripts/run_path2_c4_settlement.py"]
    if skip_dr:
        c4_args.append("--skip-dr-matrix")
        log("C4: hybrid settlement only (DR matrix skipped for overnight)")
    rc = run_step("c4_settlement", c4_args)
    if rc != 0:
        log(f"C4 failed rc={rc}; abort before C3")
        return rc
    log("C4 OK")

    if not args.skip_c3:
        rc = run_step(
            "c3_scaling",
            [
                "scripts/run_path2_c3_attention_scaling.py",
                "--ns",
                "3,5,10,20",
                "--seeds",
                "42,7,123,11,22",
            ],
        )
        if rc != 0:
            log(f"C3 failed rc={rc}")
            return rc
        log("C3 OK")
    else:
        log("C3 skipped by flag")

    log("=== Path-2 overnight pipeline complete ===")
    (LOG_DIR / "PIPELINE_DONE.txt").write_text(
        f"done at {datetime.now(timezone.utc).isoformat()}\nckpts={ckpt_count()}\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
