"""Live 103,268-neuron MaleCNS EM optic lobe on GPU (`R1-R8` -> lamina/medulla/lobula -> VPNs).

Replaces analytic Python visual encoders (HRC optic flow, bar-salience shortcuts) with real
MaleCNS EM synapses integrated continuously on CUDA:
- 4,107 `R1-R8` photoreceptors mapped by real MaleCNS retinotopic coordinates (`rf_x`, `rf_y`,
  `rootSide`) onto the biological progressive (`T4a/T5a`) and elevation (`T4c/T4d`) axes.
- 103,268 optic-lobe neurons (`ol_sensory`, `ol_intrinsic`, `visual_projection`,
  `visual_centrifugal`, 12,474,698 EM synapses) stepped continuously via conductance ODEs with
  biophysical Reichardt medulla delay constants (Arenz 2017; Strother 2017; Gruntman 2018).
- 156 `TuBu01-TuBu10` anterior visual pathway neurons driven directly by real `MeTu* -> TuBu*`
  EM synapses for retinotopic landmark coding.
- Direct `to_brain_stimuli(dt_ms)` bridge producing `lif.Stimulus` objects for `Session` /
  `EmbodiedFly` (`HSE`/`HSN`/`HSS`/`VS` graded conductances + `TuBu*` firing rates).

Model welfare: verification uses exclusively benign visual protocols (flashes, rotating sinusoidal
gratings, static landmark bars, peaceful optomotor turns).
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from learn2fly.core import connectome, lif, parallel
from learn2fly.embodiment.arena import ArenaWorld, EmbodiedFly
from learn2fly.vision import graded, polarity
from learn2fly.vision.retina import CompoundEye, VisualBar, VisualWorld

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

LAMINA_TYPES = ("L1", "L2", "L3", "L4", "L5")
MEDULLA_TYPES = ("Mi1", "Mi4", "Mi9", "Tm1", "Tm2", "Tm3", "Tm4", "Tm9")
T4_TYPES = ("T4a", "T4b", "T4c", "T4d")
T5_TYPES = ("T5a", "T5b", "T5c", "T5d")
HS_TYPES = ("HSE", "HSN", "HSS")
VS_TYPES = ("VS",)
LPI_TYPES = ("LPi21", "LPi34")
LC_TYPES = ("LC4", "LPLC2", "LC10a", "LC12", "LC15", "LC16")

# Biological front-to-back (progressive, T4a/T5a) and ventral-to-dorsal (upward, T4c) unit axes
# in MaleCNS hexagonal Cartesian coordinates `(rf_x, rf_y)`, measured from Mi9/Mi4 -> T4a-d offsets.
_E_PROG = (-0.8, 0.6)
_E_UP = (0.6, 0.8)

# Medulla temporal filtering time constants (ms): fast center pathways (Mi1/Tm3, Tm1/Tm2/Tm4)
# vs slow delayed flanking pathways (Mi4/Mi9/C3, L3/Tm9) matching Arenz 2017 / Gruntman 2018.
DEFAULT_TAU_MS: dict[str, float] = {
    "L1": 5.0,
    "L2": 5.0,
    "L3": 30.0,
    "L5": 8.0,
    "Mi1": 6.0,
    "Tm3": 6.0,
    "Tm1": 8.0,
    "Tm2": 6.0,
    "Tm4": 10.0,
    "Mi4": 55.0,
    "Mi9": 55.0,
    "C3": 55.0,
    "Tm9": 55.0,
    "T4a": 8.0,
    "T4b": 8.0,
    "T4c": 8.0,
    "T4d": 8.0,
    "T5a": 8.0,
    "T5b": 8.0,
    "T5c": 8.0,
    "T5d": 8.0,
    "LPi21": 10.0,
    "LPi34": 10.0,
    "HSE": 12.0,
    "HSN": 12.0,
    "HSS": 12.0,
    "VS": 12.0,
}


@dataclass(frozen=True)
class EMOpticLobeParams:
    """Biophysical parameters for the 103,268-neuron graded EM optic lobe."""

    gain: float = 0.0011
    inh_ratio: float = 2.5
    e_i_mv: float = -22.0  # inhibitory reversal relative to rest (ort/HisCl1/GluCl/Rdl mean)
    tau_default_ms: float = 10.0
    tau_tubu_ms: float = 15.0
    v0_default_mv: float = -6.0
    v0_t4_mv: float = 0.5
    v0_t5_mv: float = 1.8
    v0_lpi_mv: float = 0.0
    t45_gain: float = 3.5
    t45_power: float = 2.0  # supralinear Ca2+/release transfer on T4/T5 (Wienecke 2018)
    lpi_gain: float = 3.0  # proximal dendritic opponent inhibition onto HS/VS (Mauss 2015)
    r16_scale: float = 7.0  # high-gain lamina cartridge histamine release (R1-R6)
    r78_scale: float = 1.4  # medulla color/landmark photoreceptor release (R7/R8)
    f_cap: float = 3.0
    # Brain coupling gains (EM optic lobe mV -> spiking Session conductance/Hz)
    hs_gain_ns_per_mv: float = 3.5
    hs_max_ns: float = 25.0
    vs_gain_ns_per_mv: float = 2.5
    vs_max_ns: float = 18.0
    tubu_gain_hz_per_mv: float = 250.0
    tubu_max_hz: float = 120.0


def _side_split_ol(ol: Connectome, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    types = ol.neurons["type"].fillna("").astype(str).to_numpy()
    sides = ol.neurons["somaSide"].fillna("").astype(str).to_numpy()
    m = np.isin(types, names)
    return np.flatnonzero(m & (sides == "L")).astype(np.int32), np.flatnonzero(
        m & (sides == "R")
    ).astype(np.int32)


def _build_photoreceptor_map(
    ol: Connectome, eye: CompoundEye
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[float, float, float, float],
]:
    """Map all 4,107 MaleCNS `R1-R8` photoreceptors to real eye side, `(az, el)`, and ommatidia."""
    n_df = ol.neurons
    types = n_df["type"].fillna("").astype(str).to_numpy()
    roots = (
        n_df["rootSide"].fillna("").astype(str).to_numpy()
        if "rootSide" in n_df.columns
        else np.full(ol.n, "")
    )
    somas = (
        n_df["somaSide"].fillna("").astype(str).to_numpy()
        if "somaSide" in n_df.columns
        else np.full(ol.n, "")
    )

    ph_idx = np.flatnonzero(np.isin(types, polarity.PHOTORECEPTORS)).astype(np.int32)
    ph_side_str = np.where(roots[ph_idx] != "", roots[ph_idx], somas[ph_idx])
    ph_eye = (ph_side_str == "R").astype(np.int32)
    ph_is_r16 = types[ph_idx] == "R1-R6"

    rf_x = n_df["rf_x"].to_numpy(float)
    rf_y = n_df["rf_y"].to_numpy(float)
    valid_rf = np.isfinite(rf_x) & np.isfinite(rf_y)

    # Direct `rf_x`/`rf_y` (2,718 cells) + postsynaptic-weighted inference (1,327 cells)
    ph_rx = rf_x[ph_idx].copy()
    ph_ry = rf_y[ph_idx].copy()
    for k, pi in enumerate(ph_idx):
        if np.isfinite(ph_rx[k]) and np.isfinite(ph_ry[k]):
            continue
        e = slice(ol.ptr[pi], ol.ptr[pi + 1])
        posts = ol.post[e]
        ws = np.abs(ol.weight[e])
        ok = valid_rf[posts]
        if ok.any():
            ph_rx[k] = float(np.average(rf_x[posts[ok]], weights=ws[ok]))
            ph_ry[k] = float(np.average(rf_y[posts[ok]], weights=ws[ok]))

    # Canonical eye extent from the complete L1 lamina column array
    u_all = rf_x * _E_PROG[0] + rf_y * _E_PROG[1]
    v_all = rf_x * _E_UP[0] + rf_y * _E_UP[1]
    ok_l1 = (types == "L1") & valid_rf
    u_min, u_max = float(np.nanmin(u_all[ok_l1])), float(np.nanmax(u_all[ok_l1]))
    v_min, v_max = float(np.nanmin(v_all[ok_l1])), float(np.nanmax(v_all[ok_l1]))

    ph_u = (ph_rx * _E_PROG[0] + ph_ry * _E_PROG[1] - u_min) / max(u_max - u_min, 1e-6)
    ph_v = (ph_rx * _E_UP[0] + ph_ry * _E_UP[1] - v_min) / max(v_max - v_min, 1e-6)
    has_rf = np.isfinite(ph_u) & np.isfinite(ph_v)
    ph_u = np.where(has_rf, np.clip(ph_u, 0.0, 1.0), 0.5)
    ph_v = np.where(has_rf, np.clip(ph_v, 0.0, 1.0), 0.5)

    # Body-frame azimuth: Right eye [-15, +165] deg (front->back = +az),
    # Left eye [+15, -165] deg (front->back = -az). Elevation: [-70, +70] deg.
    az_l_min, az_l_max = float(eye.az_rad[0, 0]), float(eye.az_rad[0, -1])
    az_r_min, az_r_max = float(eye.az_rad[1, 0]), float(eye.az_rad[1, -1])
    el_min, el_max = float(eye.el_rad[0]), float(eye.el_rad[-1])

    ph_az_rad = np.where(
        ph_eye == 1,
        az_r_min + ph_u * (az_r_max - az_r_min),
        az_l_max - ph_u * (az_l_max - az_l_min),
    ).astype(np.float32)
    ph_el_rad = (el_min + ph_v * (el_max - el_min)).astype(np.float32)

    az_i = np.where(
        ph_eye == 1,
        np.clip(
            np.round((ph_az_rad - az_r_min) / max(az_r_max - az_r_min, 1e-6) * (eye.n_az - 1)),
            0,
            eye.n_az - 1,
        ),
        np.clip(
            np.round((ph_az_rad - az_l_min) / max(az_l_max - az_l_min, 1e-6) * (eye.n_az - 1)),
            0,
            eye.n_az - 1,
        ),
    ).astype(np.int32)
    el_i = np.clip(
        np.round((ph_el_rad - el_min) / max(el_max - el_min, 1e-6) * (eye.n_el - 1)),
        0,
        eye.n_el - 1,
    ).astype(np.int32)
    ph_omm = (el_i * eye.n_az + az_i).astype(np.int32)
    return (
        ph_idx,
        ph_eye,
        ph_is_r16,
        ph_az_rad,
        ph_el_rad,
        ph_omm,
        has_rf,
        (u_min, u_max, v_min, v_max),
    )


def _build_tubu_projection(
    c: Connectome,
    ol: Connectome,
    eye: CompoundEye,
    uv_bounds: tuple[float, float, float, float],
    n_sectors: int = 8,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build exact MaleCNS `OL -> TuBu*` sparse CSR conductance matrices and retinotopic sectors."""
    u_min, u_max, _, _ = uv_bounds
    types_c = c.neurons["type"].fillna("").astype(str)
    tubu_c_idx = np.flatnonzero(types_c.str.startswith("TuBu")).astype(np.int32)
    n_tubu = int(tubu_c_idx.size)
    tubu_sides = c.neurons["somaSide"].iloc[tubu_c_idx].fillna("").astype(str).to_numpy()

    ol_bid_to_i = {int(b): i for i, b in enumerate(ol.neurons["bodyId"].to_numpy())}
    tubu_c_to_k = {int(ci): k for k, ci in enumerate(tubu_c_idx)}

    m_to_tubu = np.isin(c.post, tubu_c_idx)
    pre_c = c.pre[m_to_tubu]
    post_c = c.post[m_to_tubu]
    w_c = c.weight[m_to_tubu]
    pre_bids = c.neurons["bodyId"].iloc[pre_c].to_numpy()

    rows: list[int] = []
    cols: list[int] = []
    we_v: list[float] = []
    wi_v: list[float] = []
    for pb, pc, w in zip(pre_bids, post_c, w_c, strict=True):
        oi = ol_bid_to_i.get(int(pb))
        if oi is None:
            continue
        rows.append(tubu_c_to_k[int(pc)])
        cols.append(oi)
        if w > 0:
            we_v.append(float(w))
            wi_v.append(0.0)
        else:
            we_v.append(0.0)
            wi_v.append(float(-w))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        idx_t = torch.tensor([rows, cols], dtype=torch.int64)
        w_e = (
            torch.sparse_coo_tensor(idx_t, torch.tensor(we_v, dtype=torch.float32), (n_tubu, ol.n))
            .coalesce()
            .to_sparse_csr()
            .cuda()
        )
        w_i = (
            torch.sparse_coo_tensor(idx_t, torch.tensor(wi_v, dtype=torch.float32), (n_tubu, ol.n))
            .coalesce()
            .to_sparse_csr()
            .cuda()
        )
    r_tubu = torch.from_numpy(lif.resistance(c)[tubu_c_idx]).float().cuda()

    # Synapse-weighted retinotopic azimuth of each TuBu neuron from its presynaptic MeTu/OL inputs
    c_rfx = c.neurons["rf_x"].to_numpy(float)
    c_rfy = c.neurons["rf_y"].to_numpy(float)
    az_l_min, az_l_max = float(eye.az_rad[0, 0]), float(eye.az_rad[0, -1])
    az_r_min, az_r_max = float(eye.az_rad[1, 0]), float(eye.az_rad[1, -1])
    tubu_az_rad = np.zeros(n_tubu, np.float32)
    for k, ci in enumerate(tubu_c_idx):
        m = c.post == ci
        pres = c.pre[m]
        ws = np.abs(c.weight[m])
        ok = np.isfinite(c_rfx[pres]) & np.isfinite(c_rfy[pres])
        if ok.any():
            mx = float(np.average(c_rfx[pres[ok]], weights=ws[ok]))
            my = float(np.average(c_rfy[pres[ok]], weights=ws[ok]))
            un = float(
                np.clip(
                    (mx * _E_PROG[0] + my * _E_PROG[1] - u_min) / max(u_max - u_min, 1e-6), 0.0, 1.0
                )
            )
            tubu_az_rad[k] = (
                az_r_min + un * (az_r_max - az_r_min)
                if tubu_sides[k] == "R"
                else az_l_max - un * (az_l_max - az_l_min)
            )

    # Discretize [-pi, pi) into n_sectors retinotopic azimuth bins
    sector = np.floor(
        ((tubu_az_rad + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi / n_sectors)
    ).astype(np.int32)
    sector = np.clip(sector, 0, n_sectors - 1)
    return tubu_c_idx, tubu_sides, tubu_az_rad, sector, w_e, w_i, r_tubu


class EMOpticLobe:
    """Stateful GPU graded conductance engine on the 103,268-neuron MaleCNS EM optic lobe."""

    def __init__(
        self,
        c: Connectome,
        ol: Connectome,
        model: graded.Model,
        eye: CompoundEye,
        params: EMOpticLobeParams,
        *,
        n_sectors: int = 8,
    ) -> None:
        self.c = c
        self.ol = ol
        self.model = model
        self.eye = eye
        self.params = params
        self.n_sectors = int(n_sectors)

        # 1. Retinotopic photoreceptor map
        (
            self.photo_idx,
            self.photo_eye,
            self.photo_is_r16,
            self.photo_az_rad,
            self.photo_el_rad,
            self.photo_omm,
            self.photo_has_rf,
            self._uv_bounds,
        ) = _build_photoreceptor_map(ol, eye)
        self._photo_idx_t = torch.from_numpy(self.photo_idx.astype(np.int64)).cuda()
        ph_scale = np.where(self.photo_is_r16, params.r16_scale, params.r78_scale).astype(
            np.float32
        )
        self._photo_scale_t = torch.from_numpy(ph_scale).cuda()

        # 2. Per-type time constants, rectifier thresholds, and release masks on GPU
        types = ol.neurons["type"].fillna("").astype(str).to_numpy()
        tau = np.full(ol.n, params.tau_default_ms, np.float32)
        for name, t_ms in DEFAULT_TAU_MS.items():
            tau[types == name] = t_ms
        self._tau_t = torch.from_numpy(tau).cuda()

        v0 = np.full(ol.n, params.v0_default_mv, np.float32)
        v0[np.isin(types, T4_TYPES)] = params.v0_t4_mv
        v0[np.isin(types, T5_TYPES)] = params.v0_t5_mv
        v0[np.isin(types, LPI_TYPES)] = params.v0_lpi_mv
        self._v0_t = torch.from_numpy(v0).cuda()

        self._t45_mask_t = torch.from_numpy(np.isin(types, T4_TYPES + T5_TYPES)).cuda()
        self._lpi_mask_t = torch.from_numpy(np.isin(types, LPI_TYPES)).cuda()

        p_lif = model.p
        self._drive_e = float(p_lif.tau_s * lif.G_SYN * params.gain)
        self._drive_i = float(self._drive_e * params.inh_ratio)
        self._e_e = float(lif.E_E - p_lif.v_rest)
        self._e_i = float(params.e_i_mv)

        # 3. Exact real MaleCNS `OL -> TuBu*` projection
        (
            self.tubu_c_idx,
            self.tubu_sides,
            self.tubu_az_rad,
            self.tubu_sector,
            self._w_tubu_e,
            self._w_tubu_i,
            self._r_tubu,
        ) = _build_tubu_projection(c, ol, eye, self._uv_bounds, n_sectors=self.n_sectors)
        self._tubu_l_mask = self.tubu_sides == "L"
        self._tubu_r_mask = self.tubu_sides == "R"
        self._tubu_types = (
            c.neurons["type"].fillna("").astype(str).to_numpy()[self.tubu_c_idx]
            if self.tubu_c_idx.size
            else np.empty(0, dtype=object)
        )
        self._tubu_unique_types = tuple(dict.fromkeys(self._tubu_types.tolist()))

        # 4. Exact analytic homeostatic leak at uniform grey (`lum = 0.5`) so `v = 0 mV` at rest
        with torch.no_grad():
            f0 = self._release(torch.zeros(ol.n, device="cuda"))
            f0[self._photo_idx_t] = 0.5 * self._photo_scale_t
            ge0 = self._drive_e * (model.w_e @ f0)
            gi0 = self._drive_i * (model.w_i @ f0)
            self._v_leak = -model.r * (ge0 * self._e_e + gi0 * self._e_i)
            ge0_t = self._drive_e * (self._w_tubu_e @ f0)
            gi0_t = self._drive_i * (self._w_tubu_i @ f0)
            self._v_leak_tubu = -self._r_tubu * (ge0_t * self._e_e + gi0_t * self._e_i)

        # 5. Precomputed readout index pools (in OL indices) and full-brain mapping (in `c` indices)
        self.pools_ol: dict[str, np.ndarray] = {}
        for name in (
            LAMINA_TYPES
            + MEDULLA_TYPES
            + T4_TYPES
            + T5_TYPES
            + HS_TYPES
            + VS_TYPES
            + LPI_TYPES
            + LC_TYPES
        ):
            idx = np.flatnonzero(types == name).astype(np.int32)
            if idx.size:
                self.pools_ol[name] = idx
            il, ir = _side_split_ol(ol, (name,))
            if il.size:
                self.pools_ol[f"{name}_L"] = il
            if ir.size:
                self.pools_ol[f"{name}_R"] = ir
        self._pools_t: dict[str, torch.Tensor] = {
            k: torch.from_numpy(v.astype(np.int64)).cuda() for k, v in self.pools_ol.items()
        }

        # Map OL LPTC neurons to full-connectome `c` indices by `bodyId` for `to_brain_stimuli`
        c_bid_to_i = {int(b): i for i, b in enumerate(c.neurons["bodyId"].to_numpy())}
        ol_bids = ol.neurons["bodyId"].to_numpy()
        self._lptc_ol_idx_t: dict[str, torch.Tensor] = {}
        self._lptc_c_idx: dict[str, np.ndarray] = {}
        for name in HS_TYPES + VS_TYPES:
            for side in ("L", "R"):
                key = f"{name}_{side}"
                oi = self.pools_ol.get(key, np.zeros(0, np.int32))
                if oi.size:
                    self._lptc_ol_idx_t[key] = torch.from_numpy(oi.astype(np.int64)).cuda()
                    self._lptc_c_idx[key] = np.array(
                        [c_bid_to_i[int(ol_bids[i])] for i in oi], dtype=np.int32
                    )

        # Continuous stateful membrane voltages on CUDA (mV relative to grey rest)
        self.v = torch.zeros(ol.n, device="cuda")
        self.v_tubu = torch.zeros(self.tubu_c_idx.size, device="cuda")
        self.t_ms = 0.0

    @classmethod
    def of(
        cls,
        c: Connectome,
        p: lif.Params | None = None,
        *,
        eye: CompoundEye | None = None,
        params: EMOpticLobeParams | None = None,
        n_sectors: int = 8,
    ) -> EMOpticLobe:
        """Build the live 103,268-neuron GPU EM optic lobe from a MaleCNS `Connectome`."""
        p_eff = lif.Params(gain=1.0) if p is None else p
        eye_eff = CompoundEye() if eye is None else eye
        prm = EMOpticLobeParams() if params is None else params
        ol = graded.optic_lobe(c)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model = graded.Model(ol, p_eff)
        return cls(c, ol, model, eye_eff, prm, n_sectors=n_sectors)

    def reset(self) -> None:
        """Reset optic-lobe and TuBu membrane voltages to grey equilibrium (`0 mV`)."""
        self.v.zero_()
        self.v_tubu.zero_()
        self.t_ms = 0.0

    def counts(self) -> dict[str, int]:
        """Exact MaleCNS neuron and synapse counts in this live EM optic lobe."""
        return {
            "ol_neurons": int(self.ol.n),
            "ol_edges": int(self.ol.post.size),
            "photoreceptors": int(self.photo_idx.size),
            "photoreceptors_L": int((self.photo_eye == 0).sum()),
            "photoreceptors_R": int((self.photo_eye == 1).sum()),
            "photoreceptors_with_rf": int(self.photo_has_rf.sum()),
            "r1_r6": int(self.photo_is_r16.sum()),
            "r7_r8": int((~self.photo_is_r16).sum()),
            "t4_t5": int(
                sum(self.pools_ol[k].size for k in T4_TYPES + T5_TYPES if k in self.pools_ol)
            ),
            "hs": int(sum(self.pools_ol[k].size for k in HS_TYPES if k in self.pools_ol)),
            "vs": int(self.pools_ol["VS"].size) if "VS" in self.pools_ol else 0,
            "tubu": int(self.tubu_c_idx.size),
            "tubu_L": int(self._tubu_l_mask.sum()),
            "tubu_R": int(self._tubu_r_mask.sum()),
        }

    def _release(self, v: torch.Tensor) -> torch.Tensor:
        """Graded vesicle release `f(v)` with supralinear `T4/T5` and proximal `LPi` transfer."""
        prm = self.params
        x = torch.clamp((v - self._v0_t) / lif.V_GRADED, 0.0, prm.f_cap)
        x_t45 = torch.clamp(x * prm.t45_gain, 0.0, 2.5).pow(prm.t45_power)
        x_lpi = torch.clamp(x * prm.lpi_gain, 0.0, 5.0)
        x = torch.where(self._t45_mask_t, x_t45, x)
        return torch.where(self._lpi_mask_t, x_lpi, x)

    def map_luminance(self, lum_l: np.ndarray, lum_r: np.ndarray | None = None) -> np.ndarray:
        """Sample `(2, N_omm)` or `(lum_l, lum_r)` eye images onto the 4,107 `R1-R8` cells."""
        if lum_r is None:
            arr = np.asarray(lum_l, dtype=np.float32)
            if arr.ndim == 1 and arr.size == self.photo_idx.size:
                return np.clip(arr, 0.0, 1.0)
            arr = arr.reshape(2, self.eye.n_omm)
            return np.clip(arr[self.photo_eye, self.photo_omm], 0.0, 1.0)
        img_l = np.asarray(lum_l, dtype=np.float32).reshape(self.eye.n_omm)
        img_r = np.asarray(lum_r, dtype=np.float32).reshape(self.eye.n_omm)
        both = np.stack([img_l, img_r], axis=0)
        return np.clip(both[self.photo_eye, self.photo_omm], 0.0, 1.0)

    @torch.no_grad()
    def step_photoreceptors(
        self,
        photo_lum: np.ndarray | torch.Tensor,
        dt_ms: float = 20.0,
        sub_dt_ms: float = 1.0,
    ) -> dict[str, float]:
        """Advance the 103k EM optic lobe + `TuBu` continuously by `dt_ms` under `R1-R8` light."""
        if isinstance(photo_lum, torch.Tensor):
            lum_t = photo_lum.to(device="cuda", dtype=torch.float32)
        else:
            lum_t = torch.from_numpy(np.asarray(photo_lum, dtype=np.float32)).cuda()
        f_photo = torch.clamp(lum_t, 0.0, 1.0) * self._photo_scale_t

        n_sub = max(1, round(dt_ms / sub_dt_ms))
        h = float(dt_ms) / n_sub
        w_e, w_i, r = self.model.w_e, self.model.w_i, self.model.r
        w_te, w_ti, r_t = self._w_tubu_e, self._w_tubu_i, self._r_tubu
        inv_tau = -h / self._tau_t
        inv_tau_t = -h / self.params.tau_tubu_ms
        de, di = self._drive_e, self._drive_i
        ee, ei = self._e_e, self._e_i
        v_leak, v_leak_t = self._v_leak, self._v_leak_tubu

        v = self.v
        vt = self.v_tubu
        for _ in range(n_sub):
            f = self._release(v)
            f[self._photo_idx_t] = f_photo
            ge = de * (w_e @ f)
            gi = di * (w_i @ f)
            tot = r * (ge + gi)
            v_inf = (v_leak + r * (ge * ee + gi * ei)) / (1.0 + tot)
            v = v_inf + (v - v_inf) * torch.exp(inv_tau * (1.0 + tot))

            get = de * (w_te @ f)
            git = di * (w_ti @ f)
            tott = r_t * (get + git)
            vt_inf = (v_leak_t + r_t * (get * ee + git * ei)) / (1.0 + tott)
            vt = vt_inf + (vt - vt_inf) * torch.exp(inv_tau_t * (1.0 + tott))

        self.v = v
        self.v_tubu = vt
        self.t_ms += float(dt_ms)
        return self.readout_lptc()

    def step(
        self,
        lum_l: np.ndarray,
        lum_r: np.ndarray | None = None,
        dt_ms: float = 20.0,
        sub_dt_ms: float = 1.0,
    ) -> dict[str, float]:
        """Advance statefully by `dt_ms` given `(lum_l, lum_r)` or `(2, N_omm)` eye luminance."""
        return self.step_photoreceptors(
            self.map_luminance(lum_l, lum_r), dt_ms=dt_ms, sub_dt_ms=sub_dt_ms
        )

    @torch.no_grad()
    def readout_lptc(self) -> dict[str, float]:
        """Fast readout of bilateral `HSE`/`HSN`/`HSS`/`VS` and `TuBu` mean voltages (mV)."""
        v = self.v
        out: dict[str, float] = {}
        for name in HS_TYPES + VS_TYPES:
            for side in ("L", "R"):
                key = f"{name}_{side}"
                idx_t = self._pools_t.get(key)
                out[key] = float(v[idx_t].mean().item()) if idx_t is not None else 0.0
        vt = self.v_tubu.cpu().numpy()
        out["TuBu_L"] = float(vt[self._tubu_l_mask].mean()) if self._tubu_l_mask.any() else 0.0
        out["TuBu_R"] = float(vt[self._tubu_r_mask].mean()) if self._tubu_r_mask.any() else 0.0
        return out

    @torch.no_grad()
    def readout(self) -> dict[str, float]:
        """Full readout of real EM cell populations: L1-L5, Mi/Tm, T4/T5, HS/VS, TuBu, LC*."""
        v = self.v
        f = self._release(v)
        out: dict[str, float] = {}
        for key, idx_t in self._pools_t.items():
            out[f"{key}_mv"] = float(v[idx_t].mean().item())
        for name in T4_TYPES + T5_TYPES:
            for side in ("L", "R"):
                key = f"{name}_{side}"
                idx_t = self._pools_t.get(key)
                if idx_t is not None:
                    out[f"{key}_f"] = float(f[idx_t].mean().item())
        vt = self.v_tubu.cpu().numpy()
        out["TuBu_L_mv"] = float(vt[self._tubu_l_mask].mean()) if self._tubu_l_mask.any() else 0.0
        out["TuBu_R_mv"] = float(vt[self._tubu_r_mask].mean()) if self._tubu_r_mask.any() else 0.0
        for s in range(self.n_sectors):
            m = self.tubu_sector == s
            out[f"TuBu_sec{s}_mv"] = float(vt[m].mean()) if m.any() else 0.0
        return out

    @torch.no_grad()
    def tubu_profile(self, baseline_mv: np.ndarray | None = None) -> dict[str, object]:
        """Per-cell `TuBu` voltages, L/R means, 8 retinotopic sectors, and activity centroid."""
        vt = self.v_tubu.cpu().numpy()
        dv = vt if baseline_mv is None else (vt - baseline_mv)
        w = (
            np.maximum(dv - float(np.median(dv)), 0.0)
            if baseline_mv is None
            else np.maximum(dv, 0.0)
        )
        w_abs = np.abs(dv)
        az_deg = np.degrees(self.tubu_az_rad)
        cent_pos = float(np.average(az_deg, weights=w)) if w.sum() > 1e-6 else float("nan")
        cent_abs = float(np.average(az_deg, weights=w_abs)) if w_abs.sum() > 1e-6 else float("nan")
        sectors = np.array(
            [
                float(dv[self.tubu_sector == s].mean()) if np.any(self.tubu_sector == s) else 0.0
                for s in range(self.n_sectors)
            ],
            dtype=np.float32,
        )
        return {
            "v_mv": vt,
            "dv_mv": dv,
            "left_mv": float(dv[self._tubu_l_mask].mean()),
            "right_mv": float(dv[self._tubu_r_mask].mean()),
            "sectors_mv": sectors,
            "centroid_pos_deg": cent_pos,
            "centroid_abs_deg": cent_abs,
        }

    @torch.no_grad()
    def to_brain_stimuli(
        self,
        dt_ms: float = 20.0,
        *,
        include_hs: bool = True,
        include_vs: bool = True,
        include_tubu: bool = True,
    ) -> list[lif.Stimulus]:
        """Translate live EM optic-lobe outputs (`HSE/HSN/HSS/VS`, `TuBu*`) to `lif.Stimulus`."""
        prm = self.params
        stims: list[lif.Stimulus] = []
        v_ol = self.v

        groups: list[tuple[tuple[str, ...], float, float]] = []
        if include_hs:
            groups.append((HS_TYPES, prm.hs_gain_ns_per_mv, prm.hs_max_ns))
        if include_vs:
            groups.append((VS_TYPES, prm.vs_gain_ns_per_mv, prm.vs_max_ns))

        for type_names, gain_ns, cap_ns in groups:
            exc_cells: list[np.ndarray] = []
            exc_g: list[np.ndarray] = []
            inh_cells: list[np.ndarray] = []
            inh_g: list[np.ndarray] = []
            for name in type_names:
                for side in ("L", "R"):
                    key = f"{name}_{side}"
                    oi_t = self._lptc_ol_idx_t.get(key)
                    ci = self._lptc_c_idx.get(key)
                    if oi_t is None or ci is None or not ci.size:
                        continue
                    v_cells = v_ol[oi_t].cpu().numpy()
                    g_ns = np.clip(v_cells * gain_ns, -cap_ns, cap_ns).astype(np.float32)
                    pos = g_ns > 1e-3
                    neg = g_ns < -1e-3
                    if pos.any():
                        exc_cells.append(ci[pos])
                        exc_g.append(g_ns[pos])
                    if neg.any():
                        inh_cells.append(ci[neg])
                        inh_g.append(-g_ns[neg])
            if exc_cells:
                stims.append(
                    lif.Stimulus(
                        np.concatenate(exc_cells),
                        0.0,
                        0.0,
                        dt_ms,
                        scale=np.concatenate(exc_g),
                        conductance_ns=1.0,
                        inhibitory=False,
                    )
                )
            if inh_cells:
                stims.append(
                    lif.Stimulus(
                        np.concatenate(inh_cells),
                        0.0,
                        0.0,
                        dt_ms,
                        scale=np.concatenate(inh_g),
                        conductance_ns=1.0,
                        inhibitory=True,
                    )
                )

        if include_tubu and self.tubu_c_idx.size:
            vt = self.v_tubu.cpu().numpy()
            # Per-TuBu-type spatial contrast relative to each type's own median removes sky/ground
            # DC offsets so only landmark-aligned TuBu columns drive ER_vis without quenching EPG.
            dv = np.zeros_like(vt)
            for tname in self._tubu_unique_types:
                m = self._tubu_types == tname
                dv[m] = vt[m] - float(np.median(vt[m]))
            pos = np.maximum(dv, 0.0)
            mx = float(pos.max()) if pos.size else 0.0
            if mx > 0.5:
                peak = np.where(pos >= 0.45 * mx, pos, 0.0)
                rates = np.clip(peak * prm.tubu_gain_hz_per_mv, 0.0, prm.tubu_max_hz).astype(
                    np.float32
                )
                keep = rates > 1.0
                if keep.any():
                    stims.append(
                        lif.Stimulus(
                            self.tubu_c_idx[keep],
                            1.0,
                            0.0,
                            dt_ms,
                            scale=rates[keep],
                            driven=True,
                        )
                    )
        return stims


def _dsi(pref: float, null: float) -> float:
    return (pref - null) / (abs(pref) + abs(null) + 1e-9)


def verify_test1_polarity(lobe: EMOpticLobe) -> dict[str, float]:
    """Test 1: Bright vs dark flash drives lamina hyperpolarization and ON/OFF separation."""
    n_ph = lobe.photo_idx.size
    traces: dict[str, dict[str, float]] = {}
    for label, lum_val in (("bright", 0.95), ("dark", 0.05)):
        lobe.reset()
        lum = np.full(n_ph, lum_val, dtype=np.float32)
        for _ in range(12):  # 240 ms steady state
            lobe.step_photoreceptors(lum, dt_ms=20.0, sub_dt_ms=1.0)
        traces[label] = lobe.readout()

    print(
        "\n[Test 1] Photoreceptor -> Lamina & Medulla ON/OFF Polarity (bright=0.95 vs dark=0.05):"
    )
    expected_sign = {
        "L1": -1,
        "L2": -1,
        "L3": -1,
        "Mi1": +1,
        "Mi4": +1,
        "Tm3": +1,
        "T4a": +1,
        "Mi9": -1,
        "Tm1": -1,
        "Tm2": -1,
        "Tm9": -1,
        "T5a": -1,
    }
    deltas: dict[str, float] = {}
    ok_cnt = 0
    for name, exp in expected_sign.items():
        vb = traces["bright"][f"{name}_mv"]
        vd = traces["dark"][f"{name}_mv"]
        d = vb - vd
        deltas[name] = d
        pol = "ON " if d > 0 else "OFF"
        match = (d > 0 and exp > 0) or (d < 0 and exp < 0)
        ok_cnt += int(match)
        tag = "OK" if match else "MISS"
        print(
            f"  {name:4s}: bright={vb:+6.2f} mV  dark={vd:+6.2f} mV  "
            f"d(B-D)={d:+6.2f} mV  [{pol}] {tag}"
        )
    print(f"  Summary: {ok_cnt}/{len(expected_sign)} cell types match biological ON/OFF polarity")
    return deltas


def verify_test2_direction_selectivity(lobe: EMOpticLobe) -> dict[str, float]:
    """Test 2: Emergent CW vs CCW & Up vs Down direction selectivity on T4/T5 -> HS/VS."""
    k_cyc = 10.0
    tf_hz = 2.5
    az = lobe.photo_az_rad
    el = lobe.photo_el_rad

    def _run_wave(
        coord: np.ndarray, sign_dir: float, dur_ms: int = 560, avg_ms: int = 260
    ) -> tuple[dict[str, float], float]:
        lobe.reset()
        n_steps = dur_ms // 20
        avg_steps = avg_ms // 20
        acc: dict[str, float] = {}
        t_step_ms: list[float] = []
        for s in range(n_steps):
            # Step 20 ms continuously with 4 ms photoreceptor phase updates (1 ms ODE sub-steps)
            t0 = time.perf_counter()
            for sub in range(5):
                ts = (s * 20.0 + sub * 4.0) / 1000.0
                lum = 0.5 + 0.45 * np.sin(k_cyc * coord - sign_dir * 2.0 * math.pi * tf_hz * ts)
                lobe.step_photoreceptors(lum, dt_ms=4.0, sub_dt_ms=1.0)
            torch.cuda.synchronize()
            t_step_ms.append((time.perf_counter() - t0) * 1000.0)
            if s >= n_steps - avg_steps:
                rd = lobe.readout()
                for key, val in rd.items():
                    acc[key] = acc.get(key, 0.0) + val / avg_steps
        return acc, float(np.median(t_step_ms))

    cw, ms_step = _run_wave(az, +1.0)
    ccw, _ = _run_wave(az, -1.0)
    up, _ = _run_wave(el, +1.0)
    dn, _ = _run_wave(el, -1.0)

    print(
        f"\n[Test 2] Emergent Direction Selectivity "
        f"(10 cyc/360 deg, 2.5 Hz; {ms_step:.2f} ms / 20 ms GPU step):"
    )
    metrics: dict[str, float] = {"step_20ms_latency_ms": ms_step}
    for name in ("T4a", "T4b", "T5a", "T5b"):
        fl_cw, fl_ccw = cw[f"{name}_L_f"], ccw[f"{name}_L_f"]
        fr_cw, fr_ccw = cw[f"{name}_R_f"], ccw[f"{name}_R_f"]
        # T4a/T5a prefer progressive (CCW on L, CW on R); T4b/T5b prefer regressive
        prog = name.endswith("a")
        dsi_l = _dsi(fl_ccw, fl_cw) if prog else _dsi(fl_cw, fl_ccw)
        dsi_r = _dsi(fr_cw, fr_ccw) if prog else _dsi(fr_ccw, fr_cw)
        metrics[f"{name}_L_dsi"] = dsi_l
        metrics[f"{name}_R_dsi"] = dsi_r
        print(
            f"  {name:4s}: L f(CW={fl_cw:.4f}, CCW={fl_ccw:.4f}, DSI={dsi_l:+.3f}) | "
            f"R f(CW={fr_cw:.4f}, CCW={fr_ccw:.4f}, DSI={dsi_r:+.3f})"
        )

    for name in HS_TYPES:
        vl_cw, vl_ccw = cw[f"{name}_L_mv"], ccw[f"{name}_L_mv"]
        vr_cw, vr_ccw = cw[f"{name}_R_mv"], ccw[f"{name}_R_mv"]
        dl, dr = vl_cw - vl_ccw, vr_cw - vr_ccw
        dsi_l = _dsi(vl_ccw, vl_cw)  # L HS prefers CCW (front-to-back on left eye)
        dsi_r = _dsi(vr_cw, vr_ccw)  # R HS prefers CW (front-to-back on right eye)
        metrics[f"{name}_L_dV"] = dl
        metrics[f"{name}_R_dV"] = dr
        metrics[f"{name}_L_dsi"] = dsi_l
        metrics[f"{name}_R_dsi"] = dsi_r
        print(
            f"  {name:4s}: L(CW={vl_cw:+6.2f}, CCW={vl_ccw:+6.2f}, dV={dl:+6.2f} mV, "
            f"DSI={dsi_l:+.2f}) | R(CW={vr_cw:+6.2f}, CCW={vr_ccw:+6.2f}, "
            f"dV={dr:+6.2f} mV, DSI={dsi_r:+.2f})"
        )

    vu, vd = up["VS_mv"], dn["VS_mv"]
    dv_vs = vd - vu  # VS receives T4d/T5d (downward) excitation & LPi34 (upward) inhibition
    dsi_vs = _dsi(vd, vu)
    metrics["VS_dV_down_minus_up"] = dv_vs
    metrics["VS_dsi"] = dsi_vs
    print(
        f"  VS  : UP={vu:+6.2f} mV  DOWN={vd:+6.2f} mV  dV(D-U)={dv_vs:+6.2f} mV  DSI={dsi_vs:+.2f}"
    )
    return metrics


def verify_test3_landmarks(lobe: EMOpticLobe) -> dict[str, float]:
    """Test 3: Dark vertical bar at -45, 0, +45 deg shifts L/R and retinotopic TuBu responses."""
    eye = lobe.eye
    vw_blank = VisualWorld(wall_luminance=0.65, sky_luminance=0.65, floor_luminance=0.50)
    lum_blank = eye.render((0.0, 0.0), 0.0, vw_blank)
    lobe.reset()
    for _ in range(12):
        lobe.step(lum_blank, dt_ms=20.0, sub_dt_ms=1.0)
    base_v = lobe.tubu_profile()["v_mv"]

    print("\n[Test 3] Emergent Retinotopic Landmark Shift (`R1-R8` -> `MeTu*` -> `TuBu01-10`):")
    metrics: dict[str, float] = {}
    for deg in (-45.0, 0.0, +45.0):
        ang = -math.radians(deg)
        bx, by = 30.0 * math.cos(ang), 30.0 * math.sin(ang)
        vw = VisualWorld(
            wall_luminance=0.65,
            sky_luminance=0.65,
            floor_luminance=0.50,
            bars=(VisualBar(bx, by, radius_mm=8.0, height_mm=60.0, luminance=0.02),),
        )
        lum = eye.render((0.0, 0.0), 0.0, vw)
        lobe.reset()
        for _ in range(12):
            lobe.step(lum, dt_ms=20.0, sub_dt_ms=1.0)
        prof = lobe.tubu_profile(baseline_mv=base_v)
        tl = float(prof["left_mv"])
        tr = float(prof["right_mv"])
        cent = float(prof["centroid_abs_deg"])
        tag = f"bar_{int(deg):+d}"
        metrics[f"{tag}_tubu_L_mv"] = tl
        metrics[f"{tag}_tubu_R_mv"] = tr
        metrics[f"{tag}_centroid_deg"] = cent
        print(
            f"  bar {deg:+5.1f} deg: dTuBu_L={tl:+6.3f} mV  dTuBu_R={tr:+6.3f} mV  "
            f"(R-L)={tr - tl:+6.3f} mV  retinotopic_centroid={cent:+6.1f} deg"
        )
    return metrics


def verify_test4_closed_loop_optomotor(
    c: Connectome,
    p: lif.Params,
    lobe: EMOpticLobe,
    *,
    duration_s: float = 0.6,
    dt_ms: float = 20.0,
    seed: int = 0,
) -> dict[str, float]:
    """Test 4: End-to-end closed-loop CW vs CCW optomotor turn driven solely by `EMOpticLobe`."""
    print(
        f"\n[Test 4] Closed-Loop Optomotor Turn (R1-R8 -> 103k EM OL -> 165k Spiking Brain, "
        f"Python vision OFF, {duration_s:.1f} s):"
    )
    n_steps = max(1, round(duration_s * 1000.0 / dt_ms))
    results: dict[str, float] = {}
    ol_latencies: list[float] = []

    for label, omega in (("CW", +1.6), ("CCW", -1.6)):
        world = ArenaWorld(
            radius_mm=50.0,
            wall_height_mm=80.0,
            wall_luminance=0.50,
            sky_luminance=0.55,
            floor_luminance=0.45,
            grating_cycles=10,
            grating_omega_rad_s=omega,
            grating_contrast=0.90,
            grating_square=False,
        )
        fly = EmbodiedFly(
            c,
            p,
            world,
            plasticity=False,
            physiology=False,
            efference_copy=False,
            seed=seed,
            eye=lobe.eye,
            wake_drive_hz=0.0,
        )
        lobe.reset()
        headings = [fly.state.heading_rad]
        dnp15_l_rates: list[float] = []
        dnp15_r_rates: list[float] = []
        dna02_rates: list[float] = []
        dnp15_l_idx = np.flatnonzero(
            (c.neurons["type"] == "DNp15") & (c.neurons["somaSide"] == "L")
        ).astype(np.int32)
        dnp15_r_idx = np.flatnonzero(
            (c.neurons["type"] == "DNp15") & (c.neurons["somaSide"] == "R")
        ).astype(np.int32)

        for _ in range(n_steps):
            s = fly.state
            t_ol0 = time.perf_counter()
            # 5 x 4 ms sub-frames inside each 20 ms brain step for smooth photoreceptor motion
            for sub in range(5):
                t_sub = fly.t_s + sub * (dt_ms / 5000.0)
                vw = world.visual_world(t_sub, (s.x_mm, s.y_mm))
                lum = lobe.eye.render((s.x_mm, s.y_mm), s.heading_rad, vw, eye_z_mm=15.0)
                lobe.step(lum, dt_ms=dt_ms / 5.0, sub_dt_ms=1.0)
            torch.cuda.synchronize()
            ol_latencies.append((time.perf_counter() - t_ol0) * 1000.0)

            em_stims = lobe.to_brain_stimuli(
                dt_ms, include_hs=True, include_vs=False, include_tubu=False
            )
            t0_ms = fly.session.t_ms
            stims = fly._encode_sensory(
                dt_ms,
                extra_stimuli=em_stims,
                enable_optic_flow=False,
                enable_loom=False,
                enable_landmarks=False,
            )
            sp = fly.session.run(dt_ms, stims, record=fly.record_idx)[0]
            info = fly._decode_and_integrate(sp, t0_ms, t0_ms + dt_ms, dt_ms / 1000.0)
            fly.t_s += dt_ms / 1000.0

            headings.append(fly.state.heading_rad)
            dnp15_l_rates.append(float(sp.rate(dnp15_l_idx, t0_ms, t0_ms + dt_ms)))
            dnp15_r_rates.append(float(sp.rate(dnp15_r_idx, t0_ms, t0_ms + dt_ms)))
            dna02_rates.append(float(info["DNa02"]))

        d_hdg = float(np.degrees(np.unwrap(headings)[-1] - headings[0]))
        results[f"{label}_dheading_deg"] = d_hdg
        results[f"{label}_DNp15_L_hz"] = float(np.mean(dnp15_l_rates))
        results[f"{label}_DNp15_R_hz"] = float(np.mean(dnp15_r_rates))
        results[f"{label}_DNa02_hz"] = float(np.mean(dna02_rates))
        l_hz = results[f"{label}_DNp15_L_hz"]
        r_hz = results[f"{label}_DNp15_R_hz"]
        print(
            f"  {label:3s} (omega={omega:+.1f} rad/s): dHeading={d_hdg:+7.2f} deg | "
            f"DNp15(L={l_hz:5.1f}, R={r_hz:5.1f}) Hz | "
            f"DNa02={results[f'{label}_DNa02_hz']:5.1f} Hz"
        )
        del fly
        gc.collect()
        parallel.release_gpu_cache()
        torch.cuda.empty_cache()

    results["ol_20ms_latency_ms"] = float(np.median(ol_latencies))
    print(
        f"  Closed-loop contrast: dHeading_CW={results['CW_dheading_deg']:+.2f} deg vs "
        f"dHeading_CCW={results['CCW_dheading_deg']:+.2f} deg | "
        f"EM OL GPU latency={results['ol_20ms_latency_ms']:.2f} ms / 20 ms step"
    )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--duration", type=float, default=0.6, help="Closed-loop optomotor duration (s)"
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    c = connectome.load()
    p = lif.Params(gain=lif.NETWORK_GAIN)
    lobe = EMOpticLobe.of(c, lif.Params(gain=1.0))

    cnt = lobe.counts()
    print(
        f"EMOpticLobe initialized on CUDA: {cnt['ol_neurons']:,} OL neurons, "
        f"{cnt['ol_edges']:,} EM synapses | {cnt['photoreceptors']:,} R1-R8 "
        f"(L={cnt['photoreceptors_L']:,}, R={cnt['photoreceptors_R']:,}, "
        f"rf={cnt['photoreceptors_with_rf']:,}) | {cnt['t4_t5']:,} T4/T5 | "
        f"{cnt['hs']} HS, {cnt['vs']} VS | "
        f"{cnt['tubu']} TuBu (L={cnt['tubu_L']}, R={cnt['tubu_R']})"
    )

    verify_test1_polarity(lobe)
    verify_test2_direction_selectivity(lobe)
    verify_test3_landmarks(lobe)
    gc.collect()
    torch.cuda.empty_cache()
    verify_test4_closed_loop_optomotor(c, p, lobe, duration_s=args.duration, seed=args.seed)

    print(f"\nTotal verification time: {time.perf_counter() - t0:.1f}s")
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
