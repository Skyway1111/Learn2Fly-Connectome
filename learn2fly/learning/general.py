"""A domain-general learner distilled from the fly's mushroom body: raw bits in, a signed reward,
a learned value out.

The fly's parts under the names of what they do:
- an encoder (projection neurons to Kenyon cells, APL): each expansion unit sums a few random
  input bits, its excitability tracks its own mean input, and only the most driven few percent
  fire; a unit's input availability adapts while it is driven and recovers over minutes;
- modules (compartments), each an output whose drive is every active unit's plastic strength,
  with a valence (what the output's activity does to approach) and a teacher (a dopamine type);
- teachers: a reward or punishment drives them (sugar, shock; punishment silences the reward
  teachers for a few seconds), the stimulus drives them a little (Kenyon-cell input; one
  teacher is sensitized by strong stimuli), and the outputs drive them back (MBON-to-DAN
  feedback), which is how an omitted outcome teaches;
- the rule: a teacher's burst weakens the strengths of units still active (fast and slow input
  traces), strengthens those that start firing after it (a lagged teaching trace; in relief
  modules only a slow, saturating one), restores strengths it finds weakened when no unit is
  active (unpaired teaching resets), and in consolidating modules a tag left by each pairing
  slowly opposes the weakening (nitric oxide); one module forgets on its own, one writes only
  units primed by an earlier exposure, one lets a strong stimulus's own teaching weaken primed
  units (familiarity), and the reward modules write slowly.

`distill` measures the design from the calibrated fly model (`mbrate`): valences, feedback,
stimulus and reward drives, each the fly network's own linear response around rest; the rule's
numbers are the fly's.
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
    relief_cap: float  # z_cap: the trace saturates within one burst
    consolidate: float  # eta_no
    consolidate_s: float  # tau_no
    tag_s: float  # tau_tag
    forget_s: float  # forget_s: the forgetting module's time constant
    ceiling: float  # w_max
    unit_hz: float  # kc_hz: an active unit's rate
    unit_rest_hz: float  # kc_rest_hz
    adapt_depth: float  # adapt_depth: a driven unit's availability falls toward 1 - this
    adapt_s: float  # tau_adapt
    recover_s: float  # tau_recover
    silence_s: float  # tau_inh: punishment's silencing of reward teachers outlasts it this long
    prime_s: float  # prime_s: a minute of a unit's activity primes it
    prime_life_s: float  # tau_sens: priming's and sensitization's lifetime
    express_s: float  # tau_express: each of two stages before priming or sensitization acts
    sensitize: float  # sens_rate: the sensitized teacher's gain charges with its stimulus drive
    sensitize_max: float  # sens_max
    primed_rate: float  # a3_rate: the primed module's write rate, times priming
    familiar: float  # fam_rate: the familiarity write, per Hz of the module's raw teaching
    slow_write: float  # pam_rate: the reward modules' write rate over the punishment modules'

    @classmethod
    def from_fly(cls, p: mbrate.Params) -> Rule:
        names = ("tau_k", "tau_k2", "k2", "tau_1", "tau_on", "da_half_hz", "hill", "eta_dep",
                 "eta_pot", "eta_rest", "tau_z", "eta_z", "z_cap", "eta_no", "tau_no", "tau_tag",
                 "forget_s", "w_max", "kc_hz", "kc_rest_hz", "adapt_depth", "tau_adapt",
                 "tau_recover", "tau_inh", "prime_s", "tau_sens", "tau_express", "sens_rate",
                 "sens_max", "a3_rate", "fam_rate", "pam_rate")  # fmt: skip
        return cls(*(float(getattr(p, n)) for n in names))

    @property
    def paired_hz(self) -> float:
        """A unit trace above this counts as paired (no restoration)."""
        return 0.1 * self.unit_hz


@dataclass(frozen=True)
class Design:
    """A learner's fixed structure: per module its valence, the teachers' drives and the
    output-to-teacher feedback, all in the fly's units (Hz, approach per relative strength),
    and which modules carry each special rule."""

    modules: tuple[str, ...]
    valence: np.ndarray  # (M,) approach per unit change of the module's relative drive
    feedback: np.ndarray  # (M teachers, M modules) teacher Hz per unit relative drive change
    stimulus_hz: np.ndarray  # (M,) each teacher's rate above rest during a typical stimulus
    wiring: np.ndarray | None  # (M, N) each teacher's Hz per Hz of each unit (the fly's
    # KC-to-DAN synapses, pooled per compartment); None drives each teacher at stimulus_hz
    wiring_hz: np.ndarray | None  # (M,) the wiring's share of stimulus_hz; the rest is the
    # outputs' feedback at their naive drive, the same for every stimulus
    reward_hz: np.ndarray  # (M,) during a reward alone (signed: sugar inhibits PPL1)
    punish_hz: np.ndarray  # (M,) during a punishment alone
    silenced: np.ndarray  # (M,) bool: punishment silences the teacher, with a tail
    relief: np.ndarray  # (M,) bool: strengthening only by the slow, saturating trace
    consolidating: np.ndarray  # (M,) bool: the opposing tag
    reward_module: np.ndarray  # (M,) bool: writes at the slow rate
    forgetting: np.ndarray  # (M,) bool: restores on its own over forget_s
    primed: np.ndarray  # (M,) bool: writes only primed units, at primed_rate, never restores
    sensitized: np.ndarray  # (M,) bool: the teacher's stimulus drive gains with strong stimuli
    familiar: np.ndarray  # (M,) bool: a strong stimulus's own teaching weakens primed units


def distill(depth: float = 0.75) -> tuple[Design, Rule]:
    """The design measured from the calibrated fly model: each module's strengths depressed to
    1 - depth for the battery's odours give its valence and its feedback onto every teacher
    (secants over the range learning uses, which the shunt's convexity makes steeper than the
    tangents at naive); the teachers' rates to the odours, to sugar and to shock give their
    drives."""
    from learn2fly.learning import battery, mbrate  # noqa: PLC0415

    g = mbrate.graph()
    code = mbrate.codes(battery.stimuli(battery.ROWS), g)
    p = mbrate.calibrate(g, code)
    odours = [k for k in battery.ODOURS if k not in (*battery.DILUTE, "OCT")]
    terr = list(mbrate.TERRITORIES)
    m = len(terr)
    net = mbrate.Net(g, p, code, 1 + m)
    for k in range(m):
        net.w[1 + k, net.et == k] *= 1.0 - depth

    def teachers(cue: str | None, us: int = 0) -> np.ndarray:
        """Each member's mean teacher rate above rest (signed: a reinforcer inhibits some) over
        a read of `cue` with reinforcer `us`."""
        saved = net.r.clone()
        acc = torch.zeros(net.b, m, dtype=net.r.dtype, device=net.dev)
        c = torch.full((net.b,), net.keys.index(cue) if cue else -1, device=net.dev)
        u = torch.full((net.b,), us, dtype=torch.long, device=net.dev)
        steps = round(mbrate.READ_S / p.dt_fine)
        for _ in range(steps):
            net.step(p.dt_fine, c, u, learn=False)
            acc += net.territory(net.r) - net.da_rest
        net.r = saved
        return (acc / steps).cpu().numpy()

    approach = np.mean([net.approach(o) for o in odours], 0)
    stim = np.mean([teachers(o) for o in odours], 0)
    pam = np.array([t.startswith("PAM") for t in terr])
    kcd = net.W.to_dense()[torch.as_tensor(g.dan, device=net.dev)][:, : g.kcs]  # DAN by KC
    wiring = torch.zeros(m, g.kcs, dtype=kcd.dtype, device=net.dev)
    wiring = (wiring.index_add_(0, net.dan_t, kcd) / net.dan_n[:, None]).cpu().numpy()
    wiring_hz = np.mean([wiring @ (net.codes[net.keys.index(o)].cpu().numpy() * p.kc_hz)
                         for o in odours], 0)  # fmt: skip
    design = Design(
        modules=tuple(terr),
        valence=(approach[0] - approach[1:]) / depth,
        feedback=((stim[0] - stim[1:]) / depth).T,
        stimulus_hz=stim[0],
        wiring=wiring,
        wiring_hz=np.minimum(wiring_hz, stim[0]),
        reward_hz=teachers(None, 1)[0],
        punish_hz=teachers(None, -1)[0],
        silenced=np.array([t in mbrate.PAM_SHOCK_INHIBITED for t in terr]),
        relief=np.array([t in mbrate.RELIEF for t in terr]),
        consolidating=np.array([t in mbrate.NOS for t in terr]),
        reward_module=pam,
        forgetting=np.array([t == "PPL103" for t in terr]),
        primed=np.array([t == mbrate.ALPHA3 for t in terr]),
        sensitized=np.array([t == mbrate.ALPHA3 for t in terr]),
        familiar=np.array([t == "PPL103" for t in terr]),
    )
    return design, Rule.from_fly(p)


class Encoder:
    """Raw bits to a sparse expansion code: each of `units` sums `fan_in` random input bits
    (Caron 2013: about seven claws), divides by its own mean drive over `reference` (excitability
    homeostasis), and only the `active` most driven fire, each at its drive over their mean."""

    def __init__(self, bits: int, reference: np.ndarray, units: int = 2000, fan_in: int = 7,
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
    (rows of `codes`), the reinforcer a sign (+1 reward, -1 punishment); `strong` marks the
    codes whose stimulus is strong enough to sensitize and to teach familiarity (every one by
    default)."""

    def __init__(self, design: Design, rule: Rule, codes: np.ndarray, batch: int = 1,
                 strong: Sequence[bool] | None = None, device: str | None = None,
                 seed: int = 0) -> None:  # fmt: skip
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.d, self.q, self.b = design, rule, batch
        f32 = torch.float32

        def t(x: object) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x, float), dtype=f32, device=self.dev)

        self.codes = t(codes)  # (S, N)
        self.strong = t(np.ones(len(codes)) if strong is None else strong) > 0
        n, m = self.codes.shape[1], len(design.modules)
        self.n = n
        self.valence, self.feedback = t(design.valence), t(design.feedback)
        self.stim = t(design.stimulus_hz)
        wiring = design.wiring
        if wiring is not None and wiring.shape[1] != n:
            # other units than the design's: random positive wiring, each teacher's scaled so
            # the mean code drives it at the design's wiring_hz
            w = np.random.default_rng(seed).random((len(design.modules), n))
            typical = w @ (np.asarray(codes, float).mean(0) * rule.unit_hz)
            wiring = w * (np.asarray(design.wiring_hz) / np.maximum(typical, 1e-9))[:, None]
        self.wiring = None if wiring is None else t(wiring)
        self.offset = self.stim if wiring is None else self.stim - t(design.wiring_hz)
        self.reinforce = torch.stack(
            [t(design.punish_hz), torch.zeros(m, device=self.dev), t(design.reward_hz)]
        )
        flag = {k: t(getattr(design, k)) for k in ("silenced", "relief", "consolidating",
                                                    "forgetting", "primed", "sensitized",
                                                    "familiar")}  # fmt: skip
        self.silenced, self.relief, self.consol = (
            flag["silenced"],
            flag["relief"],
            flag["consolidating"],
        )
        self.forget = flag["forgetting"] / rule.forget_s
        self.slow, self.sensitized, self.familiar = (
            flag["primed"],
            flag["sensitized"],
            flag["familiar"],
        )
        self.write_rate = torch.where(t(design.reward_module) > 0, rule.slow_write, 1.0)
        z = lambda *s: torch.zeros(batch, *s, dtype=f32, device=self.dev)  # noqa: E731
        self.w = torch.ones(batch, m, n, dtype=f32, device=self.dev)
        self.tag, self.no = z(m, n), z(m, n)
        self.x1, self.x2, self.avail = z(n), z(n), torch.ones(batch, n, dtype=f32, device=self.dev)
        self.primed, self.ready1, self.ready = z(n), z(n), z(n)
        self.trail = torch.full((batch, n), rule.unit_rest_hz, dtype=f32, device=self.dev)
        self.y1, self.y2, self.z1, self.z2 = z(m), z(m), z(m), z(m)
        self.hush, self.induced = z(m), z(m)
        self.sens = torch.ones(batch, m, dtype=f32, device=self.dev)

    def drive(self, rate: torch.Tensor) -> torch.Tensor:
        """Each module's drive relative to naive for unit rates (B, N): 1 when nothing learned."""
        r = torch.relu(rate - self.q.unit_rest_hz)
        return (self.w * r[:, None]).sum(-1) / r.sum(-1, keepdim=True).clamp(min=1e-9)

    def stimulus(self, rate: torch.Tensor) -> torch.Tensor:
        """Each teacher's drive from the active units (B, M), through the wiring."""
        if self.wiring is None:
            return torch.zeros_like(self.hush)
        return torch.relu(rate - self.q.unit_rest_hz) @ self.wiring.T

    def teachers(self, rate: torch.Tensor, x: torch.Tensor, us: torch.Tensor) -> torch.Tensor:
        """Each teacher's rate above rest: the units' drive (the sensitized teacher's gained),
        and the outputs' feedback, naive and learned, scaled by the stimulus's current activity
        (a unit's availability), plus the reinforcer's drive, less punishment's silencing."""
        evoked = torch.relu(rate - self.q.unit_rest_hz)
        activity = evoked.sum(-1, keepdim=True) / (x * self.q.unit_hz).sum(-1, keepdim=True).clamp(
            min=1e-9
        )
        fb = (self.drive(rate) - 1.0) @ self.feedback.T
        self.stim_now = self.stimulus(rate)
        hz = torch.relu(self.stim_now * self.sens + activity * (self.offset + fb)
                        + self.reinforce[us + 1])  # fmt: skip
        return hz * (1.0 - self.hush * self.silenced)

    def step(self, dt: float, cue: torch.Tensor, us: torch.Tensor) -> None:
        """`cue` (B,) a code index or -1, `us` (B,) the reinforcer's sign or 0."""
        on = cue >= 0
        self.advance(dt, self.codes[cue.clamp(min=0)] * on[:, None], us,
                     self.strong[cue.clamp(min=0)] & on)  # fmt: skip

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

    def advance(self, dt: float, x: torch.Tensor, us: torch.Tensor,
                strong: torch.Tensor | None = None) -> None:  # fmt: skip
        """One step with codes `x` (B, N), a zero row meaning no stimulus; `strong` (B,) bool,
        every stimulus by default."""
        q = self.q
        on = (x.sum(-1) > 0).to(self.w.dtype)
        strong = on if strong is None else (strong & (on > 0)).to(self.w.dtype)
        rate = q.unit_rest_hz + x * self.avail * q.unit_hz
        self.hush = torch.maximum(self.hush * np.exp(-dt / q.silence_s),
                                  (us == -1)[:, None].to(self.w.dtype))  # fmt: skip
        hz = self.teachers(rate, x, us)
        da = hz / (1.0 + (q.teach_half_hz / hz.clamp(min=1e-9)) ** q.teach_steep)
        floor = 1.0 - q.adapt_depth
        self.avail = torch.where(x > 0, floor + (self.avail - floor) * torch.exp(-dt * x / q.adapt_s),
                                 1.0 - (1.0 - self.avail) * np.exp(-dt / q.recover_s))  # fmt: skip
        evoked = torch.relu(rate - q.unit_rest_hz)

        def toward(v: torch.Tensor, aim: torch.Tensor, tau: float) -> None:
            v += (1.0 - np.exp(-dt / tau)) * (aim - v)

        # priming of units and sensitization of teachers, each expressed over two stages
        self.primed += dt * (evoked / (q.unit_hz * q.prime_s) - self.primed / q.prime_life_s)
        toward(self.ready1, self.primed.clamp(max=1.0), q.express_s)
        toward(self.ready, self.ready1, q.express_s)
        self.induced += dt * (q.sensitize * self.stim_now * self.sensitized * strong[:, None]
                              - self.induced / q.prime_life_s)  # fmt: skip
        toward(self.sens, (1.0 + self.induced).clamp(max=q.sensitize_max), q.express_s)
        onset = torch.relu(rate - self.trail)
        toward(self.trail, rate, q.onset_s)
        toward(self.x1, evoked, q.trace_fast_s)
        toward(self.x2, evoked, q.trace_slow_s)
        toward(self.y1, da, q.lag_s)
        toward(self.y2, self.y1, q.lag_s)
        toward(self.z1, da * self.relief, q.relief_s)
        self.z1.clamp_(max=q.relief_cap)
        toward(self.z2, self.z1, q.relief_s)
        # the rule on every (module, unit) strength
        trace = self.x1 + q.slow_share * self.x2  # (B, N)
        d = da[:, :, None]
        paired = trace[:, None] * d
        idle = torch.relu(1.0 - trace / q.paired_hz)[:, None]
        rate_m = torch.where(self.slow[:, None] > 0, q.primed_rate * self.ready[:, None], 1.0)
        rate_m = rate_m * self.write_rate[:, None]
        back = (
            (q.reset * d + self.forget[:, None])
            * idle
            * (1.0 - self.slow)[:, None]
            * torch.relu(1.0 - self.w)
        )
        own = (hz * self.familiar * strong[:, None])[:, :, None]  # raw teaching, familiarity
        familiar = q.familiar * self.ready[:, None] * trace[:, None] * own
        weaken = (q.weaken * rate_m * paired + familiar) * self.w - back
        self.tag += dt * (paired * self.consol[:, None] - self.tag / q.tag_s)
        self.no += (1.0 - np.exp(-dt / q.consolidate_s)) * (self.tag - self.no)
        late = q.strengthen * self.y2 * (1.0 - self.relief) + q.relief * self.z2
        grow = rate_m * late[:, :, None] * onset[:, None] * (q.ceiling - self.w)
        grow = grow + q.consolidate * self.no * torch.relu(1.0 - self.w)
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
        """Per individual, the learned approach to a stimulus (a code index, or codes (B, N)),
        with the units' availability as it stands."""
        x = self.codes[cue].expand(self.b, -1) if isinstance(cue, int) else torch.as_tensor(
            np.asarray(cue), dtype=self.w.dtype, device=self.dev)  # fmt: skip
        rate = self.q.unit_rest_hz + x * self.avail * self.q.unit_hz
        return ((self.drive(rate) - 1.0) @ self.valence).cpu().numpy()
