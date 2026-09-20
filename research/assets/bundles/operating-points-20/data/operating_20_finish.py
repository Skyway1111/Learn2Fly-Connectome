"""Run the remaining campaign gates sequentially inside the workstation limits."""
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

JOBS = (
    ("baseline-20-summaries", "data.operating_20_summaries"),
    ("operating-20-acquisition", "data.operating_20_acquisition"),
    ("operating-20-embedding", "data.operating_20_embedding"),
    ("reflexes-20", "learn2fly.validation.reflexes"),
    ("physiology-20", "learn2fly.validation.physiology"),
    ("physiology-20-candidate", "learn2fly.validation.physiology --candidate"),
    ("heldout-20", "learn2fly.validation.heldout --seeds 6"),
    ("baseline-20-scorecard", "learn2fly.learning.baseline --blocks scorecard --seeds 6"),
    ("teaching-20-launch", "learn2fly.learning.teaching --blocks launch"),
    ("tests-operating-20-complete", "pytest tests -x"),
    ("conditioning-20", "learn2fly.learning.conditioning"),
)

if __name__ == "__main__":
    report = Path("data/operating-20-gates.json")
    start = [name for name, _ in JOBS].index(sys.argv[1]) if len(sys.argv) > 1 else 0
    rows = json.loads(report.read_text()) if start and report.exists() else []
    for label, command in JOBS[start:]:
        if psutil.virtual_memory().available < 16 * (1 << 30):
            print("Waiting for 16 GiB available RAM before the next capped job.", flush=True)
            while psutil.virtual_memory().available < 16 * (1 << 30):
                time.sleep(5)
        started = time.perf_counter()
        print(f"Starting {label}", flush=True)
        path = Path("data") / f"{label}.log"
        with path.open("w", encoding="utf-8") as log:
            code = subprocess.call([sys.executable, "-u", "-m", "learn2fly.core.limited",
                                    "--", "-u", "-m", *command.split()],
                                   stdout=log, stderr=subprocess.STDOUT)
        row = {"gate": label, "exit": code, "wall_s": time.perf_counter()-started}
        rows.append(row)
        report.write_text(json.dumps(rows, indent=2)+"\n")
        print(row, flush=True)
        if (code not in (0, 1) or (command.startswith("pytest ") and code)
                or "Traceback (most recent call last)" in path.read_text()):
            raise SystemExit(f"Execution failure in {path}; subsequent gates were not started.")
