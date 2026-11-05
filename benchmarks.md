# Benchmarks

Current numbers on the development machine (RTX 5080, 16 cores), 2026-11-05. Earlier
measurements are in git history.

| What | Time |
|---|---|
| `check --watch`, save to report | 4.5 s |
| `check`, cold process | 8.5 s (2.2 s of it importing torch) |
| `check --kernel`, f64 GPU vs CPU on 5,000 cells | 3.5 s |
| A joint read: 7,272 brain-seconds over 90 launches of 18 runs | 68 s, 58 s of it in the kernel |
| Kernel, joint workload (whole brain, 18 runs, 6.2 s under sugar) | 7.4 ms per brain-second |
| Graph load (cached CSR) | 0.2 s |
| Extension import while its sources are unchanged | 0.1 s; a rebuild about 40 s |
| Poisson input, 64 runs x 7.2 s x 4,000 cells, on the device | 0.1 s |
| Joint readout fit (L-BFGS-B, exact gradients) | 0.9 s |

Kernel phases per 1.8 ms block on the joint workload (CTA 0's clock): scan 55 us, lanes 92 us
(404k of 2.97M lanes active), scatter 20 us, barrier wait 35 us.
`python -m learn2fly.validation.gpu_probe` measures the phases; a joint read's split comes from
timing `gpu.ext().run` against `gpu.launch`.
