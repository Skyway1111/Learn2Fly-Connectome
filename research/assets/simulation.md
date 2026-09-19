# Simulation assets

Source figures retain their original pixels. Derived overlays are extraction aids, not additional
biological observations. Historical scripts and logs retain the configurations they recorded.
The maintained builders and scientific interpretation are linked from the [catalog](README.md).

| Artifact | Role | Bytes |
|---|---|---:|
| [data/astra-fly-or-fly-like-run.log](../../data/astra-fly-or-fly-like-run.log) | historical run record | 120,026 |
| [data/astra-loom-run.log](../../data/astra-loom-run.log) | historical run record | 283,244 |
| [data/astra-step5-run.log](../../data/astra-step5-run.log) | historical run record | 253,508 |
| [data/astra-step7-run.log](../../data/astra-step7-run.log) | historical run record | 211,349 |
| [data/codex-step8.err](../../data/codex-step8.err) | historical run record | 438,422 |
| [data/note_9b_results.py](../../data/note_9b_results.py) | historical experiment script | 6,698 |
| [data/note_9c_static.py](../../data/note_9c_static.py) | historical experiment script | 1,958 |
| [data/pytest-8c.log](../../data/pytest-8c.log) | historical run record | 5,431 |
| [data/pytest-loom.log](../../data/pytest-loom.log) | historical run record | 574 |
| [data/pytest-step6.log](../../data/pytest-step6.log) | historical run record | 567 |
| [data/pytest-waveform.log](../../data/pytest-waveform.log) | historical run record | 560 |
| [data/summarize_step1.py](../../data/summarize_step1.py) | historical experiment script | 953 |
| [data/tests-15a-final-cpu.log](../../data/tests-15a-final-cpu.log) | historical run record | 550 |
| [data/tests-15a-final-gpu.log](../../data/tests-15a-final-gpu.log) | historical run record | 3,138 |
| [data/tests-15a-gpu.log](../../data/tests-15a-gpu.log) | historical run record | 2,494 |
| [data/tests-9-final.log](../../data/tests-9-final.log) | historical run record | 574 |
| [data/tests-9e-parity.log](../../data/tests-9e-parity.log) | historical run record | 3,112 |
| [data/tests-9e.log](../../data/tests-9e.log) | historical run record | 5,531 |
| [data/tests-9g.log](../../data/tests-9g.log) | historical run record | 561 |
| [data/tests-step1.log](../../data/tests-step1.log) | historical run record | 1,356 |
| [data/tests-step2-gpu-quick.log](../../data/tests-step2-gpu-quick.log) | historical run record | 2,087 |
| [data/tests-step2.log](../../data/tests-step2.log) | historical run record | 2,611 |
| [data/tests-step1-learning.log](../../data/tests-step1-learning.log) | run record | 642 |
| [data/tests-step3.log](../../data/tests-step3.log) | historical run record | 642 |
| [data/gpu-hashes-master.log](../../data/gpu-hashes-master.log) | run record, the first slice hashes, float reads differing between processes | 357 |
| [data/gpu-hashes-master2.log](../../data/gpu-hashes-master2.log) | run record, the same code in a second process | 589 |
| [data/gpu-hashes-pre.log](../../data/gpu-hashes-pre.log) | run record, the pinned slices before A1 | 493 |
| [data/gpu-hashes-a1.log](../../data/gpu-hashes-a1.log) | run record, A1 against the pre-A1 reference | 1,045 |
| [data/gpu-hashes-a2-auto.log](../../data/gpu-hashes-a2-auto.log) | run record, the kernel's causal rule in heads, float sums | 1,028 |
| [data/gpu-hashes-a2-on.log](../../data/gpu-hashes-a2-on.log) | run record, the per-pair kernel rule throughout | 1,019 |
| [data/gpu-hashes-fx.log](../../data/gpu-hashes-fx.log) | run record, fixed-point sums, the reference after them | 493 |
| [data/gpu-hashes-fx2.log](../../data/gpu-hashes-fx2.log) | run record, a second process against the fixed-point reference | 1,033 |
| [data/gpu-hashes-fac-on.log](../../data/gpu-hashes-fac-on.log) | run record, the dose-group kernel rule throughout | 1,027 |
| [data/gpu-hashes-anc-on.log](../../data/gpu-hashes-anc-on.log) | run record, the anchored kernel rule throughout | 1,043 |
| [data/partb-panel-2026-09-18.json](../../data/partb-panel-2026-09-18.json) | source/derived dataset, part B's four designs and two judgements | 125,673 |
| [docs/plans/2026-09-18-gpu-resident.md](../../docs/plans/2026-09-18-gpu-resident.md) | plan, the GPU-resident streams | 4,667 |
| [docs/plans/2026-09-18-part-b.md](../../docs/plans/2026-09-18-part-b.md) | plan, part B's one-barrier kernel | 16,307 |
| [data/gpu-rows-s0.log](../../data/gpu-rows-s0.log) | run record, part B's S0 rows | 1,326 |
| [data/gpu-rows-s0.json](../../data/gpu-rows-s0.json) | source/derived dataset, part B's S0 rows | 1,339 |
| [data/gpu-hashes-s0.log](../../data/gpu-hashes-s0.log) | run record, part B's reference hashes before S1 | 493 |
| [data/gpu-hashes-s1.log](../../data/gpu-hashes-s1.log) | run record, S1 against S0, byte-identical | 1,033 |
| [data/gpu-rows-s1.log](../../data/gpu-rows-s1.log) | run record, part B's S1 rows | 1,326 |
| [data/gpu-rows-s1.json](../../data/gpu-rows-s1.json) | source/derived dataset, part B's S1 rows | 1,338 |
| [data/gpu-rows-pre-coalesce.log](../../data/gpu-rows-pre-coalesce.log) | run record, rows before the run-fastest probes | 1,394 |
| [data/gpu-rows-coalesce.log](../../data/gpu-rows-coalesce.log) | run record, rows after them, the probe overhead in one process | 1,367 |
| [data/gpu-rows-coalesce.json](../../data/gpu-rows-coalesce.json) | source/derived dataset, the same rows | 1,400 |
| [data/gpu-hashes-coalesce.log](../../data/gpu-hashes-coalesce.log) | run record, the run-fastest probes against S1b, byte-identical | 1,035 |
