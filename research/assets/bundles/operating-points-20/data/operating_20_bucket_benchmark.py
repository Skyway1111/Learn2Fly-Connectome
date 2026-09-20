import time
from types import SimpleNamespace

import numpy as np
import torch

from learn2fly.core import gpu, lif


def host(ctx, window, step0):
    a, end = window
    b, delay = len(ctx.params), ctx.params[0].steps(ctx.params[0].delay)
    ptr, nrn = ctx.force_ptr.cpu().numpy(), ctx.force_nrn.cpu().numpy()
    at = np.concatenate([np.repeat(np.arange(end-a, dtype=np.int64), np.diff(p[a:end+1]))
                         for p in ptr]) + step0
    sizes = ptr[:, end] - ptr[:, a]
    run = np.repeat(np.arange(b), sizes)
    cell = np.concatenate([nrn[p[a]:p[end]] for p in ptr])
    block = at // delay
    order = np.argsort(block, kind="stable")
    counts = np.bincount(block-step0//delay, minlength=(step0%delay+end-a+delay-1)//delay)
    return tuple(torch.from_numpy(x).cuda() for x in (
        np.r_[0, counts.cumsum()].astype(np.int32),
        (cell[order]*b+run[order]).astype(np.int32), 1 << (36+at[order]%delay)))


assert gpu.available()
rng = np.random.default_rng(20260920)
for b, steps, window in ((2, 1000, (0, 1000)), (24, 1000, (20, 40)),
                          (6, 1200000, (0, 1200000))):
    counts = rng.poisson(.8, (b, steps))
    ptr = np.c_[np.zeros(b, np.int64), counts.cumsum(axis=1)]
    ptr += np.r_[0, ptr[:-1, -1].cumsum()][:, None]
    total = int(ptr[-1, -1])
    ctx = SimpleNamespace(params=[lif.Params(gain=1.)]*b,
        force_ptr=torch.from_numpy(ptr.astype(np.int32)).cuda(),
        force_nrn=torch.from_numpy(rng.integers(0, 5000, total, dtype=np.int32)).cuda())
    step0 = 10**10 + 17
    old, new = host(ctx, window, step0), gpu.bucketed(ctx, window, step0)
    assert all(torch.equal(a, z) for a, z in zip(old, new, strict=True))
    times = []
    for function in (host, gpu.bucketed):
        samples = []
        for _ in range(5):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = function(ctx, window, step0)
            torch.cuda.synchronize()
            samples.append(time.perf_counter()-started)
        times.append(float(np.median(samples)))
    print(b, steps, window, len(new[1]), "events; host/current median seconds", times,
          "exact parity", flush=True)
