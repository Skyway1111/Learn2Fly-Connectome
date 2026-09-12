# Benchmarks

Machine: 16 cores, 32 GB RAM, Python 3.14, numba 0.64. Full traced MaleCNS graph, 165,122 neurons,
25,563,197 edges, dt 0.1 ms.

| what | wall s per simulated s | activity | command |
|---|---|---|---|
| `lif.run`, sugar 100 Hz trial, gain 0.49 | 0.38-0.40 | 0.2% of neurons spike | `python reflexes.py`, row "sugar trial wall s per simulated s" |
| `lif.run`, rewired nulls, same trial | 0.38-0.56 | 0.1-3.7% | same row, null tables |
| `connectome.load()` | 16 s once | | `python reflexes.py`, first line |
| `connectome.rewired(seed)`, full graph | 3.2 s per seed, 3.9 s with `within=type` | | `python reflexes.py`, null provenance lines |
| Whole gate, 3 seeds, real + 2 nulls, 21 s simulated per wiring | 74 s | | `python reflexes.py`, last line |

Measured 2026-09-12 with a browser holding one core; the kernel runs on 14 of the 16 cores
(`lif.py`), which is what makes it robust to that. With all 16 threads on the same load the
sugar trial took 0.59-8.1 s per simulated second and the gate 122-206 s.

The kernel is the disposable probe's 2.5 s per simulated second at 8% active, made parallel over
256 neuron chunks. Per step: integrate 165k neurons in parallel, deliver spikes serially. Step 3
moves it to the GPU and batches brains.
