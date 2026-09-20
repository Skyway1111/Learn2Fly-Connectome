"""Archive the campaign's frozen inputs, derived evidence, controls, and source metadata."""
from pathlib import Path
import subprocess

from learn2fly.core import model_identity

model_identity.PACKAGES += ("pywin32", "psutil")
paths = set()
for pattern in (
    "data/baseline-20-*", "data/setpoint-20*", "data/operating-20-*",
    "data/operating_20_*.py", "data/*-20.log", "data/physiology-20*.log", "data/reflexes-20*.log",
    "data/huang-2024/*.parquet", "data/hige-2015/baseline.parquet",
    "data/tests-operating-20-*.log",
):
    paths.update(p for p in Path().glob(pattern) if p.is_file())
paths.update(p for p in Path("data/operating").rglob("*") if p.is_file())
paths.update(Path(p) for p in subprocess.check_output(
    ["git", "diff", "--name-only", "HEAD", "--", "tests"], text=True).splitlines())
paths.update(Path(p) for p in (
    "data/papers/huang-2024/zenodo.json", "data/papers/huang-2024/Figure1.zip",
    "data/tests-operating-20-complete.log",
    "data/tests-operating-20-registers-fixed.log",
    "data/tests-operating-20-feedback-green.log",
    "data/tests-operating-20-window-green.log",
    "data/tests-operating-20-input-budget-green.log",
))
assert all(p.exists() for p in paths)
written = model_identity.bundle("operating-points-20", sorted(paths))
bad = model_identity.check("operating-points-20")
assert not bad, bad
print(f"{written}: {len(paths)} files, all digests intact")
