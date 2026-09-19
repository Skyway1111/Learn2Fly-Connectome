# Windows build and scripting findings

## Paths and text files

Git Bash maps `/tmp` to the Windows temporary directory. Native Python does not apply that
mapping. Temporary scripts use `tempfile.gettempdir()` or an explicit absolute path.
`Path.write_text` uses Windows newline translation unless `newline` is specified. A script
that repeatedly replaces LF-delimited text can otherwise create doubled carriage returns.
Repository text writers use explicit UTF-8 encoding and newline handling.

The root data exclusion in `.gitignore` is `/data/`. An unanchored `data/` pattern also
ignores topic documentation under `research/data/`.

## The package and its scripts

Every module runs from the repository root as `python -m learn2fly.<topic>.<name>`; the
outputs are written to `data/` by a relative path, so another working directory scatters them.
Inputs resolve through `learn2fly.DATA`, so tests and imports work from anywhere. A build
script's body sits under a `main()` guard: `build_graph` once ran its whole rebuild on import,
so a package-wide import smoke test rewrote `data/malecns-v1.0/` (byte-identical, by the graph
hash). The model identity's `code` hash covers every source under `learn2fly/`, `.cuh`
included; before the package it globbed `*.py` and three GPU suffixes and left `rule.cuh` out,
so a rule change on the device could keep an identity line's `code` field.

## CUDA installer and compiler

The recorded CUDA 12.8 installer uses `thrust_12.8`, not `cccl_12.8`. An unknown component
aborted the historical silent install with code `0xE0E00019` and no useful console message.
The installer log in `%TEMP%/NvidiaLogging` listed valid component names.
The recorded component set was `nvcc_12.8`, `cudart_12.8`, `nvrtc_12.8`,
`nvrtc_dev_12.8`, `thrust_12.8`, and `visual_studio_integration_12.8`.
The project environment and installation paths are in [CLAUDE.md](../../CLAUDE.md).
Header boundaries and case-insensitive MSVC environment keys are in [GPU findings](gpu-findings.md).

## Historical editing environment

The development environment used additional plugin edit hooks beyond repository Ruff rules.
Some hooks rejected backslashes in heredoc bodies even when the shell delimiter was quoted.
Standalone temporary script files avoided that parser limitation.
Temporary probes sometimes required `# ruff: noqa: T201` under those hooks.
Those restrictions describe the recorded tool environment, not current project policy.

The canonical repository lint settings are `pyproject.toml`, including 100-column formatting.
Formatting without project configuration uses Ruff's 88-column default.
The historical comment-length hook ran at turn completion, so a successful write did not
establish that its later lint check would pass.

## Parallel agents on one GPU

Six agents ran steps 7 and 8 in git worktrees under `Learn2Fly-wt/`, each branch
`campaign/<track>`, with `data/` a junction to the main checkout's directory, since every
module hard-codes the main checkout's absolute data path. Heavy GPU jobs ran through
`~/.claude/tools/gpu-run.py`, a directory lock with stale-pid recovery that also gives each
worktree its own `TORCH_EXTENSIONS_DIR`, so a worktree that edits `learn2fly/core/cuda/` never rebuilds over
another's cache. Two findings. The lock is not a queue: a waiter polls every 5 s and can lose
to a later arrival, and one job waited 79 min for 26 min of compute, so a fair queue is the
upgrade if this runs again. A script in `data/` that calls `Path(__file__).resolve()` follows
the junction into the main checkout and imports the main checkout's modules, not the
worktree's; such probes insert the worktree root on `sys.path` explicitly.

Removing a worktree that holds the junction: unlink the junction first with
`cmd /c rmdir <worktree>\data`, which drops the link and never its target, where `rmdir /s`,
`Remove-Item -Recurse` and any recursive delete follow it into the shared data. Check the main
checkout's `data/` file count, then `git worktree remove`, `git branch -d` and the empty
`Learn2Fly-wt/`, and the worktree's build cache under `~/.claude/tools/torch-ext/<name>`.
From Git Bash, `cmd //c rmdir` did not find the junction's path. PowerShell's
`(Get-Item -LiteralPath $p -Force).Delete()` after checking `LinkType` is `Junction` removes the
link alone. A process that has loaded the extension locks its `.pyd`, so a worktree without its
own `TORCH_EXTENSIONS_DIR` cannot rebuild the shared cache while another run holds it.
