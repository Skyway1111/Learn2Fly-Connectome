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
    from plasticity import Rule


def experience_seed(seed: int, k: int) -> int:
    """A replicate's k-th experience seed: its own for the first, so that launch is `lif.run`."""
    return seed if k == 0 else int(np.random.SeedSequence([seed, k]).generate_state(1)[0])


class Session:
    """One brain per seed on `c` at `p`, run in lockstep; `run` continues where the last ended."""

    def __init__(
        self, c: Connectome, p: Params, seeds: Sequence[int], rule: Rule | None = None,
        branches: int = 1,
    ) -> None:  # fmt: skip
        self.c, self.p, self.seeds = c, p, tuple(seeds)
        # Runs are branch-major: run `g * len(seeds) + k` is branch g on seed k. One branch is
        # the ordinary session; `fork` makes more, each from this one's state and rule.
        self.branches = branches
        self.state: object = None  # the backend's, after the last launch
        self.t_ms = 0.0  # session time at the state; the first experience's baseline is negative
        self.experiences = 0
        # The session's plastic efficacy: the rule reads each launch's spikes and hands the next
        # launch its factor per replicate, so `launch_ms` is the resolution of efficacy changes.
        self.rule = rule
        if rule is not None and rule.w.shape[0] != self.runs:
            msg = f"the rule holds {rule.w.shape[0]} replicates, the session {self.runs}"
            raise ValueError(msg)

    @property
    def runs(self) -> int:
        return self.branches * len(self.seeds)

    def fork(self, branches: int) -> Session:
        """`branches` copies of this session in one batch, each from its state and its rule."""
        self._check_continuable()
        out = Session(self.c, self.p, self.seeds, None, branches)
        out.t_ms, out.experiences = self.t_ms, self.experiences
        out.state = parallel.tile(self.state, branches)
        out.rule = None if self.rule is None else self.rule.tile(branches)
        return out

    def run(
        self, ms: float, stimuli: Sequence[Stimulus] = (), probe: Sequence[int] = (),
        launch_ms: float | None = None,
    ) -> list[Spikes]:  # fmt: skip
        """`ms` of `stimuli` on the session's clock, one Spikes per run on session time."""
        # One raster per run, sliced per launch of `launch_ms`; a launch past a cap ends the
        # experience (docs/simulation/state-and-integration.md). A forked session takes one
        # stimulus list per branch, and every branch runs the same `ms`, so its rows share the
        # length a continued state needs.
        self._check_continuable()
        c, p = self.c, self.p
        baseline = lif.baseline_ms(c, p) if self.state is None else 0.0
        groups = list(stimuli) if self.branches > 1 else [stimuli]
        if len(groups) != self.branches:
            msg = f"{len(groups)} stimulus lists for {self.branches} branches"
            raise ValueError(msg)
        per = [lif.forced(c, g, ms, baseline) for g in groups]
        total = per[0][1]
        steps, trial0 = p.steps(total), p.steps(baseline)
        drives = [lif.drive(f, steps, p.dt) for f, _ in per]
        draw = lif._raster  # noqa: SLF001 - the session draws the raster itself
        rasters = [
            draw(c.n, per[g][0], steps, p.dt, experience_seed(seed, self.experiences))
            for g in range(self.branches)
            for seed in self.seeds
        ]
        probe = np.asarray(probe, np.int32)
        chunk = steps if launch_ms is None else max(p.steps(launch_ms), 1)
        pieces: list[list[Spikes]] = []
        rule = self.rule

        def run_of(r: int, a: int, b: int) -> lif.Run:
            ptr, nrn, stimulated = rasters[r]
            drive_idx, drive_g = drives[r // len(self.seeds)]
            return lif.Run(p, b - a, int(np.clip(trial0 - a, 0, b - a)), ptr[a : b + 1] - ptr[a],
                           nrn[ptr[a] : ptr[b]], stimulated, probe, drive_idx, drive_g[:, a:b],
                           plastic=None if rule is None else (rule.comp.edges, rule.factor(r)))  # fmt: skip

        # The GPU's context holds the whole experience once, its factors as they stand now;
        # each launch then hands it the rule's changes since (`Rule.updates`) and its window.
        # A backend that advances the rule itself takes it whole and needs no chunking: the
        # efficacy then moves every 1.8 ms block, finer than any `launch_ms` (gpu-design.md).
        whole = [run_of(k, 0, steps) for k in range(len(rasters))]
        # The kernel advances the rule only where the launch would otherwise be cut up for it.
        # Its phase costs a fixed amount per 1.8 ms block whatever fires, so one long launch is
        # cheaper with the rule on the host, and a probed head cut into 2 ms launches is not
        # (benchmarks.md, the rule's two shapes). `parallel.RULE_ON_DEVICE` forces either side.
        want = parallel.RULE_ON_DEVICE
        able = rule is not None and rule.watch is None
        view = rule.device_view() if able and (chunk < steps if want is None else want) else None
        context = parallel.prepare(c, whole, self.state, view)
        on_device = parallel.carries_rule(context)
        if on_device:
            context.rule.t0_ms = -trial0 * p.dt + self.t_ms
            chunk = steps
        updates = None if rule is None else [rule.updates(k) for k in range(len(rasters))]
        for a in range(0, steps, chunk):
            b = min(a + chunk, steps)
            # A launch on a context runs its window of the resident experience and reads nothing
            # off the runs; only this process's kernel needs one cut to the window.
            runs = whole if context is not None else [run_of(k, a, b) for k in range(len(rasters))]
            got, self.state = parallel.launch(
                c, runs, self.state, context=context, window=(a, b),
                eff_updates=None if a == 0 or on_device else updates,
            )  # fmt: skip
            at = int(np.clip(trial0 - a, 0, b - a))  # the window's trial start, as a backend clips it
            offset = a + at - trial0  # launch step to trial step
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
            if rule is not None and not on_device:  # the record, then the next launch's factor
                rule.observe(pieces[-1], (b - trial0) * p.dt + self.t_ms, sweep=b == steps)
                rule.apply()
                updates = [rule.updates(k) for k in range(len(rasters))]
        if on_device:  # the kernel's state back where the report reads it
            parallel.download_rule(context)
            rule.factors[:] = parallel.efficacy(context).T
            rule.dirty[:] = True
            rule.swept = (steps - trial0) * p.dt + self.t_ms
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

    def snapshot(self) -> tuple[object, float, int, Rule | None]:
        """A copy of the session's state and its rule's, for a probe that could change memory."""
        self._check_continuable()
        rule = None if self.rule is None else self.rule.copy()
        return parallel.snapshot(self.state), self.t_ms, self.experiences, rule

    def _check_continuable(self) -> None:
        if not parallel.continuable(self.state):
            msg = "the last launch censored a replicate: restore a snapshot before continuing"
            raise ValueError(msg)

    def restore(self, snapshot: tuple[object, float, int, Rule | None]) -> None:
        state, self.t_ms, self.experiences, rule = snapshot
        self.state = parallel.snapshot(state)
        self.rule = None if rule is None else rule.copy()
