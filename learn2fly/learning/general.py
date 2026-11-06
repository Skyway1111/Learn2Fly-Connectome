"""A domain-general learner distilled from the fly's mushroom body: raw bits in, a signed reward,
a learned value out.

The fly's parts under the names of what they do:
- an encoder (projection neurons to Kenyon cells, APL): each expansion unit sums a few random
  input bits, its excitability tracks its own mean input, and only the most driven few percent
  fire;
- modules (compartments), each an output whose drive is every active unit's plastic strength,
  with a valence (what the output's activity does to approach) and a teacher (a dopamine type);
- teachers: a reward or punishment drives them (sugar, shock), the stimulus drives them a
  little (Kenyon-cell input), and the outputs drive them back (MBON-to-DAN feedback), which
  is how an omitted outcome teaches;
- the rule: a teacher's signal weakens the strengths of units still active (fast and slow
  input traces), strengthens those that start firing after it (a lagged teaching trace; in
  relief modules only a slow one), restores strengths it finds weakened when no unit is
  active (unpaired teaching resets), and in consolidating modules a tag left by each pairing
  slowly opposes the weakening (nitric oxide).

`distill` measures the design from the calibrated fly model (`mbrate`): valences, feedback,
stimulus and reward drives, each the fly network's own linear response around rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.learning import mbrate


@dataclass(frozen=True)
class Rule:
    """The fly's fitted rule (`mbrate.Params`) under functional names."""

    trace_fast_s: float  # tau_k: an active unit's eligibility
    trace_slow_s: float  # tau_k2: its slow eligibility, charged only by long stimuli
    slow_share: float  # k2
    lag_s: float  # tau_1: each of the teaching trace's two stages, for later-starting units
    onset_s: float  # tau_on: a unit's start is its rate over this trailing mean
    teach_half_hz: float  # da_half_hz: a teacher writes only in bursts above about this
    teach_steep: float  # hill
    weaken: float  # eta_dep
    strengthen: float  # eta_pot
    reset: float  # eta_rest: unpaired teaching restores weakened strengths
    relief_s: float  # tau_z: relief modules' slow strengthening trace
    relief: float  # eta_z
    consolidate: float  # eta_no
    consolidate_s: float  # tau_no
    tag_s: float  # tau_tag
    ceiling: float  # w_max
    unit_hz: float  # kc_hz: an active unit's rate
    unit_rest_hz: float  # kc_rest_hz

    @classmethod
    def from_fly(cls, p: mbrate.Params) -> Rule:
        names = ("tau_k", "tau_k2", "k2", "tau_1", "tau_on", "da_half_hz", "hill",
                 "eta_dep", "eta_pot", "eta_rest", "tau_z", "eta_z", "eta_no", "tau_no",
                 "tau_tag", "w_max", "kc_hz", "kc_rest_hz")  # fmt: skip
        return cls(*(float(getattr(p, n)) for n in names))


@dataclass(frozen=True)
class Design:
    """A learner's fixed structure: per module its valence, the teachers' drives and the
    output-to-teacher feedback, all in the fly's units (Hz, approach per relative strength)."""

    modules: tuple[str, ...]
    valence: np.ndarray  # (M,) approach per unit change of the module's relative drive
    feedback: np.ndarray  # (M teachers, M modules) teacher Hz per unit relative drive change
    stimulus_hz: np.ndarray  # (M,) each teacher's phasic rate during a typical stimulus
    reward_hz: np.ndarray  # (M,) during a reward alone
    punish_hz: np.ndarray  # (M,) during a punishment alone
    relief: np.ndarray  # (M,) bool: strengthening only by the slow trace
    consolidating: np.ndarray  # (M,) bool: the opposing tag


def distill(eps: float = 0.25) -> tuple[Design, Rule]:
    """The design measured from the calibrated fly model: each module's strengths scaled by
    1 + eps for the bank's odours gives its valence and its feedback onto every teacher; the
    teachers' phasic rates to the odours, to sugar and to shock give their drives."""
    from learn2fly.learning import battery, mbrate  # noqa: PLC0415

    g = mbrate.graph()
    code = mbrate.codes(battery.stimuli(battery.ROWS), g)
    p = mbrate.calibrate(g, code)
    odours = [k for k in battery.ODOURS if k != "OCT"]
    terr = list(mbrate.TERRITORIES)
    m = len(terr)
    net = mbrate.Net(g, p, code, 1 + m)
    for k in range(m):
        net.w[1 + k, net.et == k] *= 1.0 + eps

    def teachers(cue: str | None, us: int = 0) -> np.ndarray:
        """Each member's mean phasic teacher rate over a read of `cue` with reinforcer `us`."""
        saved = net.r.clone()
        acc = torch.zeros(net.b, m, dtype=net.r.dtype, device=net.dev)
        c = torch.full((net.b,), net.keys.index(cue) if cue else -1, device=net.dev)
        u = torch.full((net.b,), us, dtype=torch.long, device=net.dev)
        steps = round(mbrate.READ_S / p.dt_fine)
        for _ in range(steps):
            net.step(p.dt_fine, c, u, learn=False)
            acc += torch.relu(net.territory(net.r) - net.da_rest)
        net.r = saved
        return (acc / steps).cpu().numpy()

    approach = np.mean([net.approach(o) for o in odours], 0)
    stim = np.mean([teachers(o) for o in odours], 0)
    design = Design(
        modules=tuple(terr),
        valence=(approach[1:] - approach[0]) / eps,
        feedback=((stim[1:] - stim[0]) / eps).T,
        stimulus_hz=stim[0],
        reward_hz=teachers(None, 1)[0],
        punish_hz=teachers(None, -1)[0],
        relief=np.array([t in mbrate.RELIEF for t in terr]),
        consolidating=np.array([t in mbrate.NOS for t in terr]),
    )
    return design, Rule.from_fly(p)


class Encoder:
    """Raw bits to a sparse expansion code: each of `units` sums `fan_in` random input bits
    (Caron 2013: about seven claws), divides by its own mean drive over `reference` (excitability
    homeostasis), and only the `active` most driven fire, each at its drive over their mean."""

    def __init__(self, bits: int, reference: np.ndarray, units: int = 4000, fan_in: int = 7,
                 active: float = 0.06, seed: int = 0) -> None:  # fmt: skip
        rng = np.random.default_rng(seed)
        self.wiring = np.stack([rng.choice(bits, fan_in, replace=False) for _ in range(units)])
        self.active = active
        self.mean = self.drive(np.asarray(reference, float)).mean(0)
        self.mean[self.mean <= 0] = np.inf

    def drive(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, float)[..., self.wiring].sum(-1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(..., bits) to (..., units)."""
        d = self.drive(x) / self.mean
        k = max(1, round(self.active * d.shape[-1]))
        cut = -np.partition(-d, k - 1, axis=-1)[..., k - 1 : k]
        on = (d >= cut) & (d > 0)
        out = np.where(on, d, 0.0)
        return out / np.maximum(
            out.sum(-1, keepdims=True) / np.maximum(on.sum(-1, keepdims=True), 1), 1e-9
        )


class Learner:
    """A batch of learners on one clock over a design and rule; stimuli are expansion codes
    (rows of `codes`), the reinforcer a sign (+1 reward, -1 punishment)."""

    def __init__(self, design: Design, rule: Rule, codes: np.ndarray, batch: int = 1,
                 device: str | None = None) -> None:  # fmt: skip
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.d, self.q, self.b = design, rule, batch
        f32 = torch.float32

        def t(x: object) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x, float), dtype=f32, device=self.dev)

        self.codes = t(codes)  # (S, N)
        n, m = self.codes.shape[1], len(design.modules)
        self.valence, self.feedback = t(design.valence), t(design.feedback)
        self.stim, self.relief, self.consol = (
            t(design.stimulus_hz),
            t(design.relief),
            t(design.consolidating),
        )
        self.reinforce = torch.stack(
            [t(design.punish_hz), torch.zeros(m, device=self.dev), t(design.reward_hz)]
        )
        z = lambda *s: torch.zeros(batch, *s, dtype=f32, device=self.dev)  # noqa: E731
        self.w = torch.ones(batch, m, n, dtype=f32, device=self.dev)
        self.tag, self.no = z(m, n), z(m, n)
        self.x1, self.x2 = z(n), z(n)
        self.trail = torch.full((batch, n), rule.unit_rest_hz, dtype=f32, device=self.dev)
        self.y1, self.y2, self.z1, self.z2 = z(m), z(m), z(m), z(m)

    def drive(self, rate: torch.Tensor) -> torch.Tensor:
        """Each module's drive relative to naive for unit rates (B, N): 1 when nothing learned."""
        r = torch.relu(rate - self.q.unit_rest_hz)
        return (self.w * r[:, None]).sum(-1) / r.sum(-1, keepdim=True).clamp(min=1e-9)

    def teach(self, rate: torch.Tensor, on: torch.Tensor, us: torch.Tensor) -> torch.Tensor:
        """Each teacher's transduced signal: stimulus and feedback while a stimulus is on, plus
        the reinforcer's drive."""
        q = self.q
        fb = (self.drive(rate) - 1.0) @ self.feedback.T
        hz = torch.relu(on[:, None] * (self.stim + fb) + self.reinforce[us + 1])
        return hz / (1.0 + (q.teach_half_hz / hz.clamp(min=1e-9)) ** q.teach_steep)

    def step(self, dt: float, cue: torch.Tensor, us: torch.Tensor) -> None:
        """`cue` (B,) a code index or -1, `us` (B,) the reinforcer's sign or 0."""
        on = (cue >= 0).to(self.w.dtype)
        self.advance(dt, self.codes[cue.clamp(min=0)] * on[:, None], us)

    def present(self, x: np.ndarray, us: np.ndarray, seconds: float, dt: float = 0.05) -> None:
        """Each individual sees its row of codes `x` (zeros for none) for `seconds`, its
        reinforcer `us` throughout."""
        x = torch.as_tensor(np.asarray(x), dtype=self.w.dtype, device=self.dev)
        u = torch.as_tensor(np.asarray(us), dtype=torch.long, device=self.dev)
        for _ in range(round(seconds / dt)):
            self.advance(dt, x, u)

    def wait(self, seconds: float, dt: float = 5.0) -> None:
        """Nothing on for `seconds`, in steps of at most `dt`."""
        n = max(1, round(seconds / dt))
        none = torch.zeros(self.b, dtype=torch.long, device=self.dev)
        blank = torch.zeros_like(self.x1)
        for _ in range(n):
            self.advance(seconds / n, blank, none)

    def advance(self, dt: float, x: torch.Tensor, us: torch.Tensor) -> None:
        """One step with codes `x` (B, N), a zero row meaning no stimulus."""
        q = self.q
        on = (x.sum(-1) > 0).to(self.w.dtype)
        rate = q.unit_rest_hz + x * q.unit_hz
        da = self.teach(rate, on, us)

        def toward(x: torch.Tensor, aim: torch.Tensor, tau: float) -> None:
            x += (1.0 - np.exp(-dt / tau)) * (aim - x)

        onset = torch.relu(rate - self.trail)
        toward(self.trail, rate, q.onset_s)
        evoked = torch.relu(rate - q.unit_rest_hz)
        toward(self.x1, evoked, q.trace_fast_s)
        toward(self.x2, evoked, q.trace_slow_s)
        toward(self.y1, da, q.lag_s)
        toward(self.y2, self.y1, q.lag_s)
        toward(self.z1, da * self.relief, q.relief_s)
        toward(self.z2, self.z1, q.relief_s)
        d = da[:, :, None]
        paired = (self.x1 + q.slow_share * self.x2)[:, None] * d
        weaken = q.weaken * paired * self.w - q.reset * d * torch.relu(1.0 - self.w)
        self.tag += dt * (paired * self.consol[:, None] - self.tag / q.tag_s)
        self.no += (1.0 - np.exp(-dt / q.consolidate_s)) * (self.tag - self.no)
        late = q.strengthen * self.y2 * (1.0 - self.relief) + q.relief * self.z2
        grow = (late[:, :, None] * onset[:, None] + q.consolidate * self.no) * (q.ceiling - self.w)
        self.w = (self.w + dt * (grow - weaken)).clamp(0.0, q.ceiling)

    def run(self, timelines: Sequence[Sequence[tuple[float, float, int, int]]], fine: float = 0.01,
            coarse: float = 0.2, rest: float = 5.0) -> None:  # fmt: skip
        """Per individual, events (start, end, cue index or -1, reinforcer sign), aligned to end
        together; fine steps within 3 s of any edge, coarse while anything is on, else rest."""
        ends = [max((e[1] for e in tl), default=0.0) for tl in timelines]
        span = max(ends)
        ev = np.array([(i, s + span - d, e + span - d, c, u)
                       for i, (tl, d) in enumerate(zip(timelines, ends, strict=True))
                       for s, e, c, u in tl if c >= 0 or u], float).reshape(-1, 5)  # fmt: skip
        edges = np.unique(ev[:, 1:3])
        t = min(0.0, float(ev[:, 1].min(initial=0.0)))
        while t < span - 1e-9:
            live = (ev[:, 1] <= t) & (t < ev[:, 2])
            ahead, behind = edges[edges > t + 1e-9], edges[edges <= t + 1e-9]
            since = t - behind[-1] if behind.size else np.inf
            to_next = ahead[0] - t if ahead.size else span - t
            dt = fine if since < 3.0 or to_next < 0.05 else (coarse if live.any() else rest)
            dt = min(dt, max(fine, to_next), span - t)
            cue = np.full(self.b, -1)
            us = np.zeros(self.b, dtype=int)
            for i, _, _, c, u in ev[live]:
                if c >= 0:
                    cue[int(i)] = int(c)
                if u:
                    us[int(i)] = int(u)
            self.step(
                dt, torch.as_tensor(cue, device=self.dev), torch.as_tensor(us, device=self.dev)
            )
            t += dt

    def value(self, cue: int | np.ndarray) -> np.ndarray:
        """Per individual, the learned approach to a stimulus (a code index, or codes (B, N))."""
        x = self.codes[cue].expand(self.b, -1) if isinstance(cue, int) else torch.as_tensor(
            np.asarray(cue), dtype=self.w.dtype, device=self.dev)  # fmt: skip
        return ((self.drive(x * self.q.unit_hz) - 1.0) @ self.valence).cpu().numpy()
