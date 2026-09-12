# Benchmarks

Machine: 16 cores, 32 GB RAM, Python 3.14, numba 0.64. Full traced MaleCNS graph, 165,122 neurons,
25,563,197 edges, dt 0.1 ms.

| what | wall s per simulated s | activity | command |
|---|---|---|---|
| `lif.run`, sugar 100 Hz trial, gain 0.49 | 0.56-0.60 | 0.2% of neurons spike | `python reflexes.py`, row "sugar trial wall s per simulated s" |
| `lif.run`, rewired null, same trial | 0.58-0.68 | 0.1% | same row, null table |
| `connectome.load()` | 16 s once | | `python reflexes.py`, first line |
| Whole gate, 3 seeds, real + null, 21 s simulated per wiring | 44 s | | `python reflexes.py`, last line |

The kernel is the disposable probe's 2.5 s per simulated second at 8% active, made parallel over
256 neuron chunks. Per step: integrate 165k neurons in parallel, deliver spikes serially. Step 3
moves it to the GPU and batches brains.
