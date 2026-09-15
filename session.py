"""Replicate brains on one wiring carrying their state across launches: experiences in sequence."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

import lif
import parallel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from connectome import Connectome
    from lif import Params, Spikes, Stimulus


def experience_seed(seed: int, k: int) -> int:
    """A replicate's k-th experience seed: its own for the first, so that launch is `lif.run`."""
    return seed if k == 0 else int(np.random.SeedSequence([seed, k]).generate_state(1)[0])


class Session:
    """One brain per seed on `c` at `p`, run in lockstep; `run` continues where the last ended."""

    def __init__(self, c: Connectome, p: Params, seeds: Sequence[int]) -> None:
        self.c, self.p, self.seeds = c, p, tuple(seeds)
        self.state: object = None  # the backend's, after the last launch
        self.t_ms = 0.0  # session time at the state; the first experience's baseline is negative
        self.experiences = 0

    def run(
        self, ms: float, stimuli: Sequence[Stimulus] = (), probe: Sequence[int] = (),
        launch_ms: float | None = None,
    ) -> list[Spikes]:  # fmt: skip
        """`ms` of `stimuli` on the session's clock, one Spikes per replicate on session time."""
        # One raster per replicate, sliced per launch of `launch_ms`; a launch past a cap
        # ends the experience (docs/simulation/state-and-integration.md).
        self._check_continuable()
        c, p = self.c, self.p
        baseline = lif.baseline_ms(c, p) if self.state is None else 0.0
        forced, total = lif.forced(c, stimuli, ms, baseline)
        steps, trial0 = p.steps(total), p.steps(baseline)
        drive_idx, drive_g = lif.drive(forced, steps, p.dt)
        draw = lif._raster  # noqa: SLF001 - the session draws the raster itself
        rasters = [
            draw(c.n, forced, steps, p.dt, experience_seed(seed, self.experiences))
            for seed in self.seeds
        ]
        probe = np.asarray(probe, np.int32)
        chunk = steps if launch_ms is None else max(p.steps(launch_ms), 1)
        pieces: list[list[Spikes]] = []
        for a in range(0, steps, chunk):
            b = min(a + chunk, steps)
            runs = [
                lif.Run(p, b - a, int(np.clip(trial0 - a, 0, b - a)), ptr[a : b + 1] - ptr[a],
                        nrn[ptr[a] : ptr[b]], stimulated, probe, drive_idx, drive_g[:, a:b])
                for ptr, nrn, stimulated in rasters
            ]  # fmt: skip
            got, self.state = parallel.launch(c, runs, self.state)
            offset = a + runs[0].trial0 - trial0  # launch step to trial step
            pieces.append(
                [  # one product from the step, as `lif.launch` makes it
                    replace(
                        s, t_ms=(np.rint(s.t_ms / p.dt).astype(int) + offset) * p.dt + self.t_ms
                    )
                    for s in got
                ]
            )
            if any(s.censored for s in got):
                break
        # One launch censoring cuts the experience short for every replicate, so every
        # returned record is partial and says so; the clock stays where the runs stopped.
        censored = any(s.censored for piece in pieces for s in piece)
        if not censored:
            self.t_ms += ms
            self.experiences += 1
        return [
            replace(
                first, t_ms=np.concatenate([s.t_ms for s in run]),
                neuron=np.concatenate([s.neuron for s in run]),
                censored=censored,
                v=np.concatenate([s.v for s in run], 1) if probe.size else None,
                g=np.concatenate([s.g for s in run], 2) if probe.size else None,
            )
            for first, run in ((run[0], run) for run in zip(*pieces, strict=True))
        ]  # fmt: skip

    def snapshot(self) -> tuple[object, float, int]:
        """A copy of the session's state, for a probe that could itself change memory."""
        self._check_continuable()
        return parallel.snapshot(self.state), self.t_ms, self.experiences

    def _check_continuable(self) -> None:
        if not parallel.continuable(self.state):
            msg = "the last launch censored a replicate: restore a snapshot before continuing"
            raise ValueError(msg)

    def restore(self, snapshot: tuple[object, float, int]) -> None:
        self.state, self.t_ms, self.experiences = parallel.snapshot(snapshot[0]), *snapshot[1:]
