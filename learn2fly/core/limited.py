"""Run a Python command inside memory limits, with a system-RAM reserve."""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import time


def run(args, *, ram_gb=8., reserve_gb=8., vram_gb=10., workers=2):
    import psutil

    if (not all(math.isfinite(v) for v in (ram_gb, reserve_gb, vram_gb))
            or ram_gb <= 0 or reserve_gb < 0 or vram_gb <= 0 or workers < 1 or not args):
        raise ValueError("positive RAM/VRAM limits, workers, and a Python command are required")
    limit = int(min(ram_gb * (1 << 30),
                    psutil.virtual_memory().available - reserve_gb * (1 << 30)))
    if limit <= 0:
        print(f"Not started: keeping {reserve_gb:g} GiB of system RAM available.", file=sys.stderr)
        return 75
    env = os.environ | {"L2F_WORKERS": str(workers), "L2F_VRAM_GB": str(vram_gb),
                        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    if sys.platform != "win32":
        proc = subprocess.Popen([sys.executable, *args], env=env, start_new_session=True)
        print(f"Limits: {limit/(1 << 30):g} GiB RSS, {reserve_gb:g} GiB RAM reserve, "
              f"{vram_gb:g} GiB GPU allocator, {workers} CPU workers.", file=sys.stderr, flush=True)
        peak = 0
        try:
            while proc.poll() is None:
                try:
                    p = psutil.Process(proc.pid)
                    rss = p.memory_info().rss + sum(
                        c.memory_info().rss for c in p.children(recursive=True)
                    )
                    peak = max(peak, rss)
                    if rss > limit or psutil.virtual_memory().available < reserve_gb * (1 << 30):
                        print("Stopped: memory limit reached.", file=sys.stderr, flush=True)
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=5)
                        return 75
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.5)
            print(f"Peak RSS: {peak / (1 << 30):.3f} GiB.", file=sys.stderr)
            return proc.returncode
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)

    import win32api
    import win32con
    import win32event
    import win32job
    import win32process

    job = win32job.CreateJobObject(None, "")
    limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"] = (
        win32job.JOB_OBJECT_LIMIT_JOB_MEMORY | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
    limits["JobMemoryLimit"] = limit
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
    startup = win32process.STARTUPINFO()
    startup.dwFlags = win32con.STARTF_USESTDHANDLES
    startup.hStdInput = win32api.GetStdHandle(win32api.STD_INPUT_HANDLE)
    startup.hStdOutput = win32api.GetStdHandle(win32api.STD_OUTPUT_HANDLE)
    startup.hStdError = win32api.GetStdHandle(win32api.STD_ERROR_HANDLE)
    process, thread, _, _ = win32process.CreateProcess(
        sys.executable, subprocess.list2cmdline([sys.executable, *args]), None, None, True,
        win32con.CREATE_SUSPENDED | win32con.CREATE_NO_WINDOW, env, None, startup)
    try:
        win32job.AssignProcessToJobObject(job, process)
        print(f"Limits: {limit/(1 << 30):g} GiB job commit, {reserve_gb:g} GiB RAM reserve, "
              f"{vram_gb:g} GiB GPU allocator, {workers} CPU workers.", file=sys.stderr, flush=True)
        win32process.ResumeThread(thread)
        while win32event.WaitForSingleObject(process, 500) == win32event.WAIT_TIMEOUT:
            if psutil.virtual_memory().available < reserve_gb * (1 << 30):
                print("Stopped: system RAM reserve reached.", file=sys.stderr, flush=True)
                win32job.TerminateJobObject(job, 75)
                win32event.WaitForSingleObject(process, 5000)
                break
        peak = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        print(f"Windows peak job counter: {peak['PeakJobMemoryUsed'] / (1 << 30):.3f} GiB "
              "(can include refused allocations).", file=sys.stderr)
        return win32process.GetExitCodeProcess(process)
    finally:
        if win32process.GetExitCodeProcess(process) == win32con.STILL_ACTIVE:
            win32api.TerminateProcess(process, 75)
        job.Close()
        thread.Close()
        process.Close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ram-gb", type=float, default=8.)
    ap.add_argument("--reserve-gb", type=float, default=8.)
    ap.add_argument("--vram-gb", type=float, default=10.)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("python_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.python_args[1:] if a.python_args[:1] == ["--"] else a.python_args
    raise SystemExit(run(command, ram_gb=a.ram_gb, reserve_gb=a.reserve_gb,
                         vram_gb=a.vram_gb, workers=a.workers))
