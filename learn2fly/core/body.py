"""Closed-loop brain-body embodiment bridge for FlyGym / NeuroMechFly v2 and VNC proprioception.

Couples a running whole-brain `session.Session` to a body simulator:
- Sensory encoding: joint angles/velocities -> MaleCNS VNC proprioceptors (`mechanosensory_proprioceptive`,
  FeCO/SNpp), tarsal contact -> tactile/gustatory afferents, locomotor speed -> octopaminergic (`OA-*`)
  arousal drive raising LPTC visual gain via `GPCR` (Chiappe 2010, Suver 2012).
- Efference copy (Kim 2015, 2017): motor-command corollary discharge suppressing expected reafferent
  optic-flow input onto lobula-plate tangential cells (`HSE`, `HSN`, `HSS`, `VS`) proportional to
  active turning/saccade motor asymmetry.
- Physiology coupling: optional `Physiology` / `PhysiologyState` integration advancing internal states
  and modulating arousal across closed-loop steps.
- Motor decoding: VNC leg/escape motor pools (`vnc_motor`, including `TTMn`/`PSI` driven via `shakB`
  electrical synapses from `DNp01`) and proboscis pools (`MN9`, `MN4a/b`) -> normalized motor drive.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome
    from learn2fly.core.physiology import Physiology, PhysiologyState
    from learn2fly.core.session import Session

MOTOR_GROUPS = {
    "escape_ttm": ("TTMn",),
    "escape_psi": ("PSI",),
    "rostrum": ("MN9",),
    "haustellum": ("MN4a", "MN4b"),
    "ti_flexor": ("Ti flexor MN", "Acc. ti flexor MN"),
    "ti_extensor": ("Ti extensor MN",),
    "tr_flexor": ("Tr flexor MN", "Acc. tr flexor MN"),
    "coxa_rotator": ("Sternal anterior rotator MN", "Sternal posterior rotator MN"),
}

HS_TYPES = ("HSE", "HSN", "HSS")
VS_TYPES = ("VS",)
TURN_TYPES = (
    "DNa01",
    "DNa02",
    "DNb01",
    "DNb02",
    "Sternal anterior rotator MN",
    "Sternal posterior rotator MN",
)


def _side_split(c: Connectome, types: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Split `types` into left (`somaSide == 'L'`) and right (`somaSide == 'R'`) int32 indices."""
    idx = c.select(list(types))
    if not idx.size or "somaSide" not in c.neurons.columns:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    sides = c.neurons["somaSide"].iloc[idx].fillna("").astype(str).to_numpy()
    return idx[sides == "L"].astype(np.int32), idx[sides == "R"].astype(np.int32)


def _net_conductance_stimuli(
    extra: Sequence[lif.Stimulus],
    suppress: dict[int, float],
    dt_ms: float,
    excite: dict[int, float] | None = None,
) -> list[lif.Stimulus]:
    """Merge efference-copy conductance (`suppress` inhibitory, `excite` excitatory) with `extra`.

    Guarantees opposite-sign conductance stimuli never overlap on the same LPTC cell (which
    `lif.drive` and `inputs.lights` forbid) by netting overlapping direct conductance drives.
    """
    if not suppress and not excite:
        return list(extra)

    # Signed efference-copy conductance per target cell (nS; negative = inhibitory at E_I).
    ec_g: dict[int, float] = {}
    for cell, g in suppress.items():
        if g > 0.0:
            ec_g[cell] = ec_g.get(cell, 0.0) - float(g)
    if excite:
        for cell, g in excite.items():
            if g > 0.0:
                ec_g[cell] = ec_g.get(cell, 0.0) + float(g)
    if not ec_g:
        return list(extra)

    out: list[lif.Stimulus] = []
    # Track cells whose direct conductance in `extra` we netted against `ec_g`.
    remaining = dict(ec_g)
    for s in extra:
        if s.conductance_ns is None or not len(s.neurons):
            out.append(s)
            continue
        nrn = np.asarray(s.neurons, np.int32)
        hit = np.array([int(i) in remaining for i in nrn], bool)
        if not hit.any():
            out.append(s)
            continue
        scale = np.ones(nrn.size, float) if s.scale is None else np.asarray(s.scale, float).copy()
        sign = -1.0 if s.inhibitory else 1.0
        g_cell = sign * float(s.conductance_ns) * scale
        for k in np.flatnonzero(hit):
            cid = int(nrn[k])
            g_cell[k] += remaining.pop(cid)
        pos = g_cell > 0.0
        neg = g_cell < 0.0
        if pos.any():
            out.append(
                replace(
                    s,
                    neurons=nrn[pos],
                    scale=g_cell[pos],
                    conductance_ns=1.0,
                    inhibitory=False,
                )
            )
        if neg.any():
            out.append(
                replace(
                    s,
                    neurons=nrn[neg],
                    scale=-g_cell[neg],
                    conductance_ns=1.0,
                    inhibitory=True,
                )
            )

    if remaining:
        inh_cells = [c for c, g in remaining.items() if g < 0.0]
        exc_cells = [c for c, g in remaining.items() if g > 0.0]
        if inh_cells:
            order = np.argsort(inh_cells)
            cells = np.asarray(inh_cells, np.int32)[order]
            scales = np.asarray([-remaining[int(c)] for c in cells], float)
            out.append(lif.Stimulus(cells, 0.0, 0.0, dt_ms, scale=scales, conductance_ns=1.0, inhibitory=True))
        if exc_cells:
            order = np.argsort(exc_cells)
            cells = np.asarray(exc_cells, np.int32)[order]
            scales = np.asarray([remaining[int(c)] for c in cells], float)
            out.append(lif.Stimulus(cells, 0.0, 0.0, dt_ms, scale=scales, conductance_ns=1.0, inhibitory=False))
    return out


@dataclass
class BodyBridge:
    """Reusable sensory-motor index map and closed-loop stepper for a MaleCNS connectome."""

    c: Connectome
    proprioceptors: np.ndarray
    tactile: np.ndarray
    octopamine: np.ndarray
    motors: dict[str, np.ndarray]
    motor_all: np.ndarray
    # Efference-copy LPTC targets and bilateral turning motor/DN readout pools
    hs_left: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    hs_right: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    vs_left: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    vs_right: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    lptc_all: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    turn_left: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    turn_right: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    record_all: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    # Optional physiology module & live closed-loop state
    physiology: Physiology | None = None
    phys_state: PhysiologyState | None = None
    last_turn: float = 0.0

    @classmethod
    def of(
        cls,
        c: Connectome,
        *,
        physiology: Physiology | None = None,
        phys_state: PhysiologyState | None = None,
    ) -> BodyBridge:
        n = c.neurons
        cls_col = n["class"].fillna("").astype(str)
        sup_col = n["superclass"].fillna("").astype(str)
        typ_col = n["type"].fillna("").astype(str)
        proprio = np.flatnonzero(
            (sup_col == "vnc_sensory") & (cls_col == "mechanosensory_proprioceptive")
        ).astype(np.int32)
        tactile = np.flatnonzero(
            (sup_col == "vnc_sensory") & (cls_col == "mechanosensory_tactile")
        ).astype(np.int32)
        oa = np.flatnonzero(typ_col.str.startswith("OA-")).astype(np.int32)
        motors = {name: c.select(list(types)) for name, types in MOTOR_GROUPS.items()}
        motor_all = np.unique(np.concatenate([v for v in motors.values() if v.size])).astype(
            np.int32
        )
        hs_left, hs_right = _side_split(c, HS_TYPES)
        vs_left, vs_right = _side_split(c, VS_TYPES)
        lptc_parts = [x for x in (hs_left, hs_right, vs_left, vs_right) if x.size]
        lptc_all = np.unique(np.concatenate(lptc_parts)).astype(np.int32) if lptc_parts else np.zeros(0, np.int32)
        turn_left, turn_right = _side_split(c, TURN_TYPES)
        rec_parts = [x for x in (motor_all, turn_left, turn_right, lptc_all) if x.size]
        record_all = np.unique(np.concatenate(rec_parts)).astype(np.int32) if rec_parts else motor_all
        state = phys_state if phys_state is not None else (None if physiology is None else physiology.state)
        return cls(
            c,
            proprio,
            tactile,
            oa,
            motors,
            motor_all,
            hs_left=hs_left,
            hs_right=hs_right,
            vs_left=vs_left,
            vs_right=vs_right,
            lptc_all=lptc_all,
            turn_left=turn_left,
            turn_right=turn_right,
            record_all=record_all,
            physiology=physiology,
            phys_state=state,
        )

    def efference_copy_suppression(
        self,
        turn_cmd: float = 0.0,
        pitch_cmd: float = 0.0,
        roll_cmd: float = 0.0,
        *,
        gain_ns: float = 2.0,
    ) -> dict[str, float]:
        """Inhibitory corollary discharge conductance (nS) onto HS/VS LPTCs (Kim 2015, 2017).

        Rightward turn (`turn_cmd > 0`) generates front-to-back reafference on the left eye,
        suppressing `hs_left`; leftward turn (`turn_cmd < 0`) suppresses `hs_right`. Pitch
        suppresses bilateral `vs_left`/`vs_right`; roll asymmetrically suppresses ipsilateral `vs`.
        """
        turn = float(np.clip(turn_cmd, -1.0, 1.0))
        pitch = float(np.clip(pitch_cmd, -1.0, 1.0))
        roll = float(np.clip(roll_cmd, -1.0, 1.0))
        g = max(float(gain_ns), 0.0)
        return {
            "hs_left_ns": g * max(turn, 0.0),
            "hs_right_ns": g * max(-turn, 0.0),
            "vs_left_ns": g * (abs(pitch) + max(roll, 0.0)),
            "vs_right_ns": g * (abs(pitch) + max(-roll, 0.0)),
        }

    def efference_copy_stimuli(
        self,
        dt_ms: float,
        *,
        turn_cmd: float = 0.0,
        pitch_cmd: float = 0.0,
        roll_cmd: float = 0.0,
        gain_ns: float = 2.0,
        bilateral: bool = False,
        extra: Sequence[lif.Stimulus] = (),
    ) -> list[lif.Stimulus]:
        """Build efference-copy LPTC conductance stimuli merged cleanly with `extra`."""
        sup = self.efference_copy_suppression(turn_cmd, pitch_cmd, roll_cmd, gain_ns=gain_ns)
        suppress: dict[int, float] = {}
        excite: dict[int, float] = {}
        for idx, g_val in (
            (self.hs_left, sup["hs_left_ns"]),
            (self.hs_right, sup["hs_right_ns"]),
            (self.vs_left, sup["vs_left_ns"]),
            (self.vs_right, sup["vs_right_ns"]),
        ):
            if g_val > 0.0 and idx.size:
                for cid in idx:
                    suppress[int(cid)] = suppress.get(int(cid), 0.0) + g_val
        if bilateral:
            # Optional contralateral disinhibition canceling regressive-flow hyperpolarization
            turn = float(np.clip(turn_cmd, -1.0, 1.0))
            g_contra = 0.4 * max(float(gain_ns), 0.0) * abs(turn)
            contra_idx = self.hs_right if turn > 0.0 else (self.hs_left if turn < 0.0 else np.zeros(0, np.int32))
            if g_contra > 0.0 and contra_idx.size:
                for cid in contra_idx:
                    excite[int(cid)] = excite.get(int(cid), 0.0) + g_contra
        return _net_conductance_stimuli(extra, suppress, dt_ms, excite if bilateral else None)

    def encode(
        self,
        dt_ms: float,
        *,
        proprio_hz: np.ndarray | float = 0.0,
        tactile_hz: np.ndarray | float = 0.0,
        locomotor: float = 0.0,
        turn_cmd: float | None = None,
        pitch_cmd: float = 0.0,
        roll_cmd: float = 0.0,
        efference_copy: bool = True,
        efference_gain_ns: float = 2.0,
        bilateral_efference: bool = False,
        phys_state: PhysiologyState | None = None,
        extra: tuple[lif.Stimulus, ...] = (),
    ) -> list[lif.Stimulus]:
        """Build one step's stimuli from proprioception, touch, locomotor arousal, and efference copy."""
        turn = self.last_turn if turn_cmd is None else float(turn_cmd)
        if efference_copy and (turn != 0.0 or pitch_cmd != 0.0 or roll_cmd != 0.0):
            stims = self.efference_copy_stimuli(
                dt_ms,
                turn_cmd=turn,
                pitch_cmd=pitch_cmd,
                roll_cmd=roll_cmd,
                gain_ns=efference_gain_ns,
                bilateral=bilateral_efference,
                extra=extra,
            )
        else:
            stims = list(extra)

        if self.proprioceptors.size and np.any(np.asarray(proprio_hz) > 0):
            scale = None if np.ndim(proprio_hz) == 0 else np.asarray(proprio_hz, float)
            rate = float(proprio_hz) if scale is None else 1.0
            stims.append(lif.Stimulus(self.proprioceptors, rate, 0.0, dt_ms, scale))
        if self.tactile.size and np.any(np.asarray(tactile_hz) > 0):
            scale = None if np.ndim(tactile_hz) == 0 else np.asarray(tactile_hz, float)
            rate = float(tactile_hz) if scale is None else 1.0
            stims.append(lif.Stimulus(self.tactile, rate, 0.0, dt_ms, scale))

        state = self.phys_state if phys_state is None else phys_state
        oa_gain = 1.0
        if state is not None and not state.is_neutral:
            # Sleep damps locomotor octopamine; AKH/hunger boosts foraging arousal
            sleep_damp = 0.55 if state.asleep else 0.35 * state.sleep_pressure
            oa_gain = float(np.clip((1.0 - sleep_damp) * (1.0 + 0.35 * state.akh), 0.1, 1.5))
        if self.octopamine.size and locomotor > 0:
            rate_oa = 40.0 * float(np.clip(locomotor, 0.0, 1.0)) * oa_gain
            stims.append(lif.Stimulus(self.octopamine, rate_oa, 0.0, dt_ms, driven=True))
        return stims

    def decode(self, spikes: lif.Spikes, t0: float, t1: float) -> dict[str, float]:
        """Mean firing rate (Hz) per motor pool over [t0, t1) ms."""
        return {name: float(spikes.rate(idx, t0, t1)) if idx.size else 0.0 for name, idx in self.motors.items()}

    def decode_turn(self, spikes: lif.Spikes, t0: float, t1: float) -> float:
        """Normalized L/R turning motor asymmetry in [-1, 1] (+1 = rightward, -1 = leftward)."""
        if not self.turn_left.size or not self.turn_right.size:
            return 0.0
        r_left = float(spikes.rate(self.turn_left, t0, t1))
        r_right = float(spikes.rate(self.turn_right, t0, t1))
        denom = r_left + r_right
        if denom <= 1e-6:
            return 0.0
        return float(np.clip((r_right - r_left) / (denom + 1.0), -1.0, 1.0))

    def step(
        self,
        sess: Session,
        dt_ms: float = 20.0,
        *,
        proprio_hz: np.ndarray | float = 0.0,
        tactile_hz: np.ndarray | float = 0.0,
        locomotor: float = 0.0,
        turn_cmd: float | None = None,
        pitch_cmd: float = 0.0,
        roll_cmd: float = 0.0,
        efference_copy: bool = True,
        efference_gain_ns: float = 2.0,
        bilateral_efference: bool = False,
        physiology: Physiology | None = None,
        phys_state: PhysiologyState | None = None,
        extra: tuple[lif.Stimulus, ...] = (),
    ) -> list[dict[str, float]]:
        """Advance `sess` by `dt_ms` with body feedback, efference copy, and optional physiology."""
        t0 = sess.t_ms
        phys = self.physiology if physiology is None else physiology
        state = self.phys_state if phys_state is None else phys_state
        if state is None and phys is not None:
            state = phys.state

        stims = self.encode(
            dt_ms,
            proprio_hz=proprio_hz,
            tactile_hz=tactile_hz,
            locomotor=locomotor,
            turn_cmd=turn_cmd,
            pitch_cmd=pitch_cmd,
            roll_cmd=roll_cmd,
            efference_copy=efference_copy,
            efference_gain_ns=efference_gain_ns,
            bilateral_efference=bilateral_efference,
            phys_state=state,
            extra=extra,
        )
        rec = self.record_all if self.record_all.size else self.motor_all
        runs = sess.run(dt_ms, stims, record=rec)
        if runs:
            self.last_turn = self.decode_turn(runs[0], t0, t0 + dt_ms)
            if phys is not None:
                self.phys_state = phys.step(
                    dt_ms / 1000.0,
                    runs[0],
                    state=state,
                    wake_activity=max(float(locomotor), 0.25),
                )
        return [self.decode(s, t0, t0 + dt_ms) for s in runs]
