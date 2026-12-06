"""Replicate brains on one wiring carrying their state across launches: experiences in sequence."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif, parallel

_DEVICE_WINDOW_MS = 10_000.0  # bounded input sorting and spike records, with state carried

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome
    from learn2fly.core.lif import Params, Spikes, Stimulus
    from learn2fly.core.plasticity_engine import WholeBrainPlasticity
    from learn2fly.learning.plasticity import Rule


def experience_seed(seed: int, k: int, key: int | str | None = None) -> int:
    """A replicate's k-th experience seed: its own for the first, so that launch is `lif.run`."""
    # `key` names an independent stream instead: one key draws one raster at any experience
    # count, so probes a pairing apart share their inputs. A str key is hashed.
    if key is not None:
        if isinstance(key, str):
            key = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "little")
        return int(np.random.SeedSequence([seed, key], spawn_key=(1,)).generate_state(1)[0])
    return seed if k == 0 else int(np.random.SeedSequence([seed, k]).generate_state(1)[0])


class Session:
    """One brain per seed on `c` at `p`, run in lockstep; `run` continues where the last ended."""

    def __init__(
        self, c: Connectome, p: Params, seeds: Sequence[int], rule: Rule | None = None,
        branches: int = 1, plasticity: WholeBrainPlasticity | None = None,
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
        if rule is not None and plasticity is not None:
            msg = "pass either `rule` or `plasticity`, not both"
            raise ValueError(msg)
        self.rule = rule
        if rule is not None and rule.w.shape[0] != self.runs:
            msg = f"the rule holds {rule.w.shape[0]} replicates, the session {self.runs}"
            raise ValueError(msg)
        self.plasticity = plasticity
        if plasticity is not None and plasticity.replicates != self.runs:
            msg = f"the plasticity engine holds {plasticity.replicates} replicates, the session {self.runs}"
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
        out.plasticity = None if self.plasticity is None else self.plasticity.tile(branches)
        return out

    def run(
        self, ms: float, stimuli: Sequence[Stimulus] = (), probe: Sequence[int] = (),
        launch_ms: float | None = None, key: int | str | None = None,
        record: Sequence[int] | None = None,
    ) -> list[Spikes]:  # fmt: skip
        """`ms` of `stimuli` on the session's clock, one Spikes per run on session time. On the
        GPU `record` limits the spike record to those cells and counts the rest (`Spikes.counts`)."""
        # One raster per run, sliced per launch of `launch_ms`, drawn from `key`'s stream if given;
        # a launch past a cap ends the experience; a fork takes one stimulus list per branch.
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
        seeds = [(g, experience_seed(seed, self.experiences, key)) for g in range(self.branches)
                 for seed in self.seeds]  # fmt: skip
        probe = np.asarray(probe, np.int32)
        chunk = steps if launch_ms is None else max(p.steps(launch_ms), 1)
        pieces: list[list[Spikes]] = []
        rule, plasticity = self.rule, self.plasticity
        rasters, drives = [], []
        if not parallel.on_gpu():  # the host draws; the GPU draws its own (`inputs.draw`)
            drives = [lif.drive(f, steps, p.dt) for f, _ in per]
            with ThreadPoolExecutor(max_workers=parallel.WORKERS) as pool:
                rasters = list(pool.map(lambda gs: lif._raster(c.n, per[gs[0]][0], steps, p.dt, gs[1]), seeds))  # noqa: SLF001

        def run_of(r: int, a: int, b: int) -> lif.Run:
            plastic = (
                None if rule is None and plasticity is None
                else (rule.comp.edges, rule.factor(r)) if rule is not None
                else (plasticity.edges, plasticity.factor(r))
            )
            if not rasters:
                return lif.Run(p, steps, trial0, None, None, None, probe, stimuli=tuple(per[seeds[r][0]][0]),
                               seed=seeds[r][1], plastic=plastic)  # fmt: skip
            ptr, nrn, stimulated = rasters[r]
            drive_idx, drive_g = drives[r // len(self.seeds)]
            window = ptr[a : b + 1]
            if ptr[a]:
                window = window - ptr[a]
            return lif.Run(p, b - a, int(np.clip(trial0 - a, 0, b - a)), window,
                           nrn[ptr[a] : ptr[b]], stimulated, probe, drive_idx, drive_g[:, a:b],
                           plastic=plastic)  # fmt: skip

        # The GPU's context holds the whole experience once and each launch hands it the rule's
        # changes since (`Rule.updates`); a backend advancing the rule needs no chunking at all.
        whole = [run_of(k, 0, steps) for k in range(self.runs)]
        # The kernel's rule phase costs a fixed amount per block whatever fires, so it runs
        # inside the launch only where the launch would be chunked anyway, and a coarse launch
        # runs frozen with the rule replayed over its record after; `RULE_ON_DEVICE` forces
        # the phase inside every launch or the host throughout. A watched rule samples on the
        # host, a frozen one's factor never moves, and only a factored rule replays.
        want = parallel.RULE_ON_DEVICE
        able = rule is not None and rule.watch is None and not rule.frozen
        view = rule.device_view() if able and want is not False else None
        bulk = view is not None and want is None and chunk >= steps
        if bulk and not view.groups[0].size:
            view, bulk = None, False
        context = parallel.prepare(c, whole, self.state, view, bulk=bulk, record=record)
        on_device = parallel.carries_rule(context)
        if on_device:
            context.rule.t_ms, context.rule.trial0 = self.t_ms, trial0
        resident = on_device or (context is not None and rule is not None and rule.frozen)
        if resident:
            chunk = steps if bulk else min(steps, max(p.steps(_DEVICE_WINDOW_MS), p.steps(p.delay)))
        updates = (
            None if rule is None and plasticity is None
            else [rule.updates(k) for k in range(self.runs)] if rule is not None
            else [plasticity.updates(k) for k in range(self.runs)]
        )
        if context is not None:  # the GPU owns its inputs; release the uploaded host arrays
            whole.clear()
            rasters.clear()
            drives.clear()
        a = 0
        while a < steps:
            b = min(a + chunk, steps)
            if resident and b < steps:  # no extra partial delay block at an internal boundary
                b -= (context.state.step + b - a) % p.steps(p.delay)
            # A launch on a context runs its window of the resident experience and reads nothing
            # off the runs; only this process's kernel needs one cut to the window.
            runs = whole if context is not None else [run_of(k, a, b) for k in range(self.runs)]
            got, self.state = parallel.launch(
                c, runs, self.state, context=context, window=(a, b),
                eff_updates=None if a == 0 or on_device else updates,
            )  # fmt: skip
            at = int(np.clip(trial0 - a, 0, b - a))  # the window's trial start, clipped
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
                if not rule.frozen:  # a frozen rule's factor never moves
                    rule.observe(pieces[-1], (b - trial0) * p.dt + self.t_ms, sweep=b == steps)
                    rule.apply()
                updates = [rule.updates(k) for k in range(self.runs)]
            elif plasticity is not None:
                plasticity.observe(
                    pieces[-1], (a - trial0) * p.dt + self.t_ms, (b - trial0) * p.dt + self.t_ms
                )
                updates = [plasticity.updates(k) for k in range(self.runs)]
            a = b
        if on_device:  # the kernel's state back where the report reads it
            parallel.download_rule(context)
            rule.factors[:] = parallel.efficacy(context).T
            rule.dirty[:] = True
            rule.swept = (steps - trial0) * p.dt + self.t_ms
        # One launch censoring cuts the experience short for every replicate, so every
        # returned record is partial and says so; the clock stays where the runs stopped.
        censored = any(s.censored for piece in pieces for s in piece)
        span = (self.t_ms, self.t_ms + ms)
        if not censored:
            self.t_ms += ms
            self.experiences += 1
        context = None
        whole.clear()
        rasters.clear()
        drives.clear()
        runs.clear()
        if len(pieces) == 1:
            return [replace(s, censored=censored, span=span) for s in pieces[0]]
        out = []
        for _ in range(self.runs):
            run = [piece.pop() for piece in pieces]  # release each individual's input pieces
            out.append(replace(
                run[0], t_ms=np.concatenate([s.t_ms for s in run]),
                neuron=np.concatenate([s.neuron for s in run]),
                censored=censored, span=span,
                counts=None if run[0].counts is None else np.sum([s.counts for s in run], axis=0),
                v=np.concatenate([s.v for s in run], 1) if probe.size else None,
                g=np.concatenate([s.g for s in run], 2) if probe.size else None,
            ))  # fmt: skip
        return out[::-1]

    def snapshot(self) -> tuple:
        """A copy of the session's state and its rule/plasticity, for a probe that could change memory."""
        self._check_continuable()
        rule = None if self.rule is None else self.rule.copy()
        if self.plasticity is None:
            return parallel.snapshot(self.state), self.t_ms, self.experiences, rule
        return parallel.snapshot(self.state), self.t_ms, self.experiences, rule, self.plasticity.copy()

    def _check_continuable(self) -> None:
        if not parallel.continuable(self.state):
            msg = "the last launch censored a replicate: restore a snapshot before continuing"
            raise ValueError(msg)

    def restore(self, snapshot: tuple) -> None:
        if len(snapshot) == 5:
            state, self.t_ms, self.experiences, rule, plasticity = snapshot
        else:
            state, self.t_ms, self.experiences, rule = snapshot
            plasticity = None
        self.state = parallel.snapshot(state)
        self.rule = None if rule is None else rule.copy()
        self.plasticity = None if plasticity is None else plasticity.copy()
