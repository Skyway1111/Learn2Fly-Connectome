# Benchmarks

Machine: 16 cores, 32 GB RAM, Python 3.14, numba 0.64. Full traced MaleCNS graph, 165,122 neurons,
25,563,197 edges, dt 0.1 ms.

| what | wall s per simulated s | activity | command |
|---|---|---|---|
| `lif.run`, sugar 100 Hz trial, gain 0.49 | 0.38-0.40 | 0.2% of neurons spike | `python reflexes.py` before the pool, row "sugar trial wall s per simulated s" |
| `lif.run`, sugar trial at `PARAMS`, one process, 14 / 8 / 4 / 2 / 1 threads | 0.50 / 0.63 / 0.68 / 1.05 / 3.17 | 1.7% | thread scan, 2026-09-12; delivery is serial and the integration pass barriers every step |
| `parallel.run_many`, 7 identical sugar trials at `PARAMS`, 7 workers x 2 threads / 4 x 3 / 2 x 7 / 1 x 14 | 0.42 / 0.51 / 0.50 / 0.55 aggregate | 1.7% | pool scan, 2026-09-12; seven concurrent 2-thread runs each take 2.8x longer than one alone: memory bandwidth on the delivery pass is the CPU ceiling |
| `reflexes.measure`, 7 trials, 7.15 s simulated, pooled | 0.48 (3.4 s) against 0.58 (4.1 s) sequential | 1.7-4% | `python reflexes.py`, row "measure wall s per simulated s, pooled" |
| `heldout.score`, 117 runs, 73 s simulated, pooled | 37-38 s against 55-61 s sequential | | `python heldout.py --seeds 2` |
| `connectome.load()` | 16 s once | | `python reflexes.py`, first line |
| `connectome.rewired(seed)`, full graph | 3.2 s per seed, 3.9 s with `within=type` | | `python reflexes.py`, null provenance lines |
| Whole gate, 3 seeds, real + 2 nulls, 21 s simulated per wiring | 74 s at gain 0.49 | | `python reflexes.py`, last line |
| `fit.py`, 300 TPE trials on one wiring, 7.15 s simulated per trial | 1,685 s real, 1,539 s mixed null, 2,080 s within-type null | 5-20 s per trial; a saturated candidate hits `SPIKE_CAP` in about 60 s | `python fit.py`, "trials ran in" lines, 2026-09-12 |
| `heldout.score`, 114 conditions, one seed, 73 s simulated | 55-61 s | | `python fit.py`, "held-out wall" lines |

Measured 2026-09-12 with a browser holding one core; the kernel runs on 14 of the 16 cores
(`lif.py`), which is what makes it robust to that. With all 16 threads on the same load the
sugar trial took 0.59-8.1 s per simulated second and the gate 122-206 s.

The kernel is the disposable probe's 2.5 s per simulated second at 8% active, made parallel over
256 neuron chunks. Per step: integrate 165k neurons in parallel, deliver spikes serially. The
CPU ceiling is about 0.4 s wall per simulated second aggregate at 2-4% activity, however the
cores are split: the delivery pass streams 8 bytes per edge of every spiker and seven
concurrent runs saturate memory bandwidth. A 300-trial fit is 2,150 simulated seconds per
wiring, so 15-20 min per wiring on CPU with the pool. `to-do.md` step 7 moves the kernel to the
GPU, 12x the bandwidth, and batches brains.
