"""Refresh progress.html independently without interrupting the running EIT job."""

import argparse
import os
import time
from pathlib import Path

from .progress_dashboard import write_dashboard


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    job_dir = root / "stage2/runs/eit_5000_cuda"
    parser.add_argument("--job-dir", type=Path, default=job_dir)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir or args.job_dir / "training"
    if args.interval <= 0:
        parser.error("--interval must be positive")
    args.job_dir.mkdir(parents=True, exist_ok=True)
    with (args.job_dir / "dashboard.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            if not lock.read(1):
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                print("Dashboard updater is already running", flush=True)
                return
        else:
            import fcntl
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                print("Dashboard updater is already running", flush=True)
                return
        print(f"Dashboard updater PID={os.getpid()}: {args.job_dir / 'progress.html'}", flush=True)
        while True:
            try:
                write_dashboard(args.job_dir, run_dir)
            except OSError as error:
                print(f"Dashboard update failed: {error}", flush=True)
            if args.once:
                return
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
