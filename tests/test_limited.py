"""Resource limits contain the whole Windows job, including child processes."""

import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")


@pytest.mark.parametrize("limited_headroom", [False, True])
def test_job_memory_limit_includes_descendants(monkeypatch, limited_headroom):
    import psutil

    from learn2fly.core.limited import run

    child = "try:\n a=bytearray(80*1024*1024)\nexcept MemoryError:\n exit(0)\nexit(9)"
    parent = ("import subprocess,sys\na=bytearray(40*1024*1024)\n"
              f"exit(subprocess.call([sys.executable,'-c',{child!r}]))")
    if limited_headroom:
        monkeypatch.setattr(psutil, "virtual_memory",
                            lambda: SimpleNamespace(available=8.1*(1 << 30)))
    assert run(["-c", parent], ram_gb=8 if limited_headroom else .1,
               reserve_gb=8 if limited_headroom else 0) == 0


def test_reserve_prevents_starting_when_memory_is_unavailable():
    from learn2fly.core.limited import run

    assert run(["-c", "exit(9)"], reserve_gb=1_000_000) == 75
