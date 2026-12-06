"""Closed-loop brain-body embodiment bridge for FlyGym / NeuroMechFly v2 and VNC proprioception.

Couples a running whole-brain `session.Session` to a body simulator:
- Sensory encoding: joint angles/velocities -> MaleCNS VNC proprioceptors (`mechanosensory_proprioceptive`,
  FeCO/SNpp), tarsal contact -> tactile/gustatory afferents, locomotor speed -> octopaminergic (`OA-*`)
  arousal drive raising LPTC visual gain via `GPCR` (Chiappe 2010, Suver 2012).
- Motor decoding: VNC leg/escape motor pools (`vnc_motor`, including `TTMn`/`PSI` driven via `shakB`
  electrical synapses from `DNp01`) and proboscis pools (`MN9`, `MN4a/b`) -> normalized motor drive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome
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


@dataclass
class BodyBridge:
    """Reusable sensory-motor index map and closed-loop stepper for a MaleCNS connectome."""

    c: Connectome
    proprioceptors: np.ndarray
    tactile: np.ndarray
    octopamine: np.ndarray
    motors: dict[str, np.ndarray]
    motor_all: np.ndarray

    @classmethod
    def of(cls, c: Connectome) -> BodyBridge:
        n = c.neurons
        cls_col = n["class"].fillna("").astype(str)
        sup_col = n["superclass"].fillna("").astype(str)
        typ_col = n["type"].fillna("").astype(str)
        proprio = np.flatnonzero((sup_col == "vnc_sensory") & (cls_col == "mechanosensory_proprioceptive")).astype(np.int32)
        tactile = np.flatnonzero((sup_col == "vnc_sensory") & (cls_col == "mechanosensory_tactile")).astype(np.int32)
        oa = np.flatnonzero(typ_col.str.startswith("OA-")).astype(np.int32)
        motors = {name: c.select(list(types)) for name, types in MOTOR_GROUPS.items()}
        motor_all = np.unique(np.concatenate([v for v in motors.values() if v.size])).astype(np.int32)
        return cls(c, proprio, tactile, oa, motors, motor_all)

    def encode(
        self,
        dt_ms: float,
        *,
        proprio_hz: np.ndarray | float = 0.0,
        tactile_hz: np.ndarray | float = 0.0,
        locomotor: float = 0.0,
        extra: tuple[lif.Stimulus, ...] = (),
    ) -> list[lif.Stimulus]:
        """Build one step's stimuli from proprioception, tarsal touch, and locomotor arousal [0, 1]."""
        stims = list(extra)
        if self.proprioceptors.size and np.any(np.asarray(proprio_hz) > 0):
            scale = None if np.ndim(proprio_hz) == 0 else np.asarray(proprio_hz, float)
            rate = float(proprio_hz) if scale is None else 1.0
            stims.append(lif.Stimulus(self.proprioceptors, rate, 0.0, dt_ms, scale))
        if self.tactile.size and np.any(np.asarray(tactile_hz) > 0):
            scale = None if np.ndim(tactile_hz) == 0 else np.asarray(tactile_hz, float)
            rate = float(tactile_hz) if scale is None else 1.0
            stims.append(lif.Stimulus(self.tactile, rate, 0.0, dt_ms, scale))
        if self.octopamine.size and locomotor > 0:
            stims.append(lif.Stimulus(self.octopamine, 40.0 * float(np.clip(locomotor, 0.0, 1.0)), 0.0, dt_ms, driven=True))
        return stims

    def decode(self, spikes: lif.Spikes, t0: float, t1: float) -> dict[str, float]:
        """Mean firing rate (Hz) per motor pool over [t0, t1) ms."""
        return {name: float(spikes.rate(idx, t0, t1)) if idx.size else 0.0 for name, idx in self.motors.items()}

    def step(
        self,
        sess: Session,
        dt_ms: float = 20.0,
        *,
        proprio_hz: np.ndarray | float = 0.0,
        tactile_hz: np.ndarray | float = 0.0,
        locomotor: float = 0.0,
        extra: tuple[lif.Stimulus, ...] = (),
    ) -> list[dict[str, float]]:
        """Advance `sess` by `dt_ms` with body feedback and return motor pool rates per replicate."""
        t0 = sess.t_ms
        stims = self.encode(dt_ms, proprio_hz=proprio_hz, tactile_hz=tactile_hz, locomotor=locomotor, extra=extra)
        runs = sess.run(dt_ms, stims, record=self.motor_all)
        return [self.decode(s, t0, t0 + dt_ms) for s in runs]
