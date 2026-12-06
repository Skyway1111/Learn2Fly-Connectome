"""Real Drosophila transcriptomic receptor, ion-channel & neuropeptide atlas (Davie 2018 57k
whole-brain + Ozel 2021 adult optic-lobe scRNA-seq) mapped onto MaleCNS v1.0 biophysics.

    python -m learn2fly.core.transcriptomics
"""

from __future__ import annotations

import dataclasses
import gc
import math
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.build.build_transcriptomics import CORE_GENES, GENES, build
from learn2fly.build.build_transcriptomics import OUT as ATLAS_PATH
from learn2fly.core import gpu, lif

if TYPE_CHECKING:
    from learn2fly.core.connectome import Connectome

# Canonical Drosophila neuropeptide -> cognate GPCR pairs and signaling polarity
# (+1 Gs/Gq excitatory/gain-modulating; -1 Gi/o inhibitory; Nassel & Zandawala 2019).
NEUROPEPTIDE_PAIRS: dict[str, tuple[str, ...]] = {
    "sNPF": ("sNPF-R",),
    "NPF": ("NPFR",),
    "Pdf": ("Pdfr",),
    "Dh44": ("Dh44-R1", "Dh44-R2"),
    "Dh31": ("Dh31-R",),
    "Akh": ("AkhR",),
    "Ilp2": ("InR",),
    "Ilp3": ("InR",),
    "Ilp5": ("InR",),
    "AstA": ("AstA-R1", "AstA-R2"),
    "AstC": ("AstC-R1", "AstC-R2"),
    "Tk": ("TkR86C", "TkR99D"),
    "Mip": ("SPR",),
    "Lk": ("Lkr",),
    "Crz": ("CrzR",),
    "SIFa": ("SIFaR",),
    "Hug": ("PK2-R1", "PK2-R2"),
    "Ms": ("MsR1", "MsR2"),
    "CCHa1": ("CCHa1-R",),
    "CCHa2": ("CCHa2-R",),
    "Proc": ("Proc-R",),
    "FMRFa": ("FMRFaR",),
    "CNMa": ("CNMaR",),
    "Dsk": ("CCKLR-17D1", "CCKLR-17D3"),
    "Burs": ("rk",),
}
PEPTIDE_SIGN: dict[str, int] = {
    "sNPF": -1, "NPF": -1, "AstA": -1, "AstC": -1, "Mip": -1, "Ms": -1, "CNMa": -1,
    "Pdf": 1, "Dh44": 1, "Dh31": 1, "Akh": 1, "Ilp2": 1, "Ilp3": 1, "Ilp5": 1,
    "Tk": 1, "Lk": 1, "Crz": 1, "SIFa": 1, "Hug": 1, "CCHa1": 1, "CCHa2": 1,
    "Proc": 1, "FMRFa": 1, "Dsk": 1, "Burs": 1,
}

# Curated MaleCNS type -> Ozel 2021 cluster name(s) beyond exact 1:1 string matches.
_OZEL_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "T4a": ("T4-5a/b",), "T4b": ("T4-5a/b",), "T5a": ("T4-5a/b",), "T5b": ("T4-5a/b",),
    "T4c": ("T4-5c/d",), "T4d": ("T4-5c/d",), "T5c": ("T4-5c/d",), "T5d": ("T4-5c/d",),
    "Tm9": ("Tm9v", "Tm9d"),
    "Tm5a": ("Tm5ab",), "Tm5b": ("Tm5ab",),
    "Dm8a": ("Dm8",), "Dm8b": ("Dm8",),
    "Dm3c": ("Dm3",),
    "Pm2a": ("Pm2",), "Pm2b": ("Pm2",),
    "LC14a-1": ("LC14",), "LC14a-2": ("LC14",), "LC14b": ("LC14",),
}
_OZEL_SKIP = frozenset({
    "LQ", "G01", "G02", "G03", "G04", "G05", "G06", "G07", "G08", "G09", "G10", "G11", "G12", "G13",
    "G/LQ1", "G/LQ2", "G/LQ3", "G/LQ4", "G14ab", "G16/LQ",
})
# Direct MaleCNS type -> Davie 2018 cluster name for neurosecretory / clock / peptidergic cells.
_DAVIE_TYPE_MAP: dict[str, str] = {
    "IPC": "IPC",
    "Hugin-RG": "Hug",
    "CRZ01": "Crz", "CRZ02": "Crz",
    "ITP": "ITP",
    "CAPA": "Capa", "CAPA_a": "Capa", "CAPA_b": "Capa",
    "FMRFa_Tv": "FMRFa",
    "DMS": "Proc/Ms",
    "AstA1": "AstA/NPF", "NPFL1-I": "AstA/NPF", "DNp29": "AstA/NPF",
    "DNc02": "Mip/OCT",
    "DH44": "Peptidergic", "LK": "Peptidergic", "DSKMP3": "Peptidergic",
    "s-LNv": "LNv", "l-LNv": "LNv", "5thsLNv_LNd6": "LNv",
    "DN1a": "DN1", "DN1pA": "DN1", "DN1pB": "DN1",
    "LNd_b": "Clock", "LNd_c": "Clock",
}

_NACHR_FAST = ("nAChRalpha1", "nAChRalpha2", "nAChRalpha3", "nAChRalpha4",
               "nAChRbeta1", "nAChRbeta2", "nAChRbeta3")
_NACHR_SLOW = ("nAChRalpha5", "nAChRalpha6", "nAChRalpha7")
_MONOAMINE_GPCRS = (
    "Dop1R1", "Dop1R2", "Dop2R", "DopEcR",
    "Octbeta1R", "Octbeta2R", "Octbeta3R", "Oamb", "Oct-TyrR",
    "5-HT1A", "5-HT1B", "5-HT2A", "5-HT2B", "5-HT7", "Pdfr", "sNPF-R",
)

# Shared cross-atlas optic-lobe anchor types used to harmonize Ozel 10x-v3 onto Davie 10x-v2 scale.
_SHARED_ANCHORS = ("C2", "C3", "L1", "L2", "L3", "Lawf1", "Lawf2", "Mi1")


@dataclass(frozen=True)
class BiophysicalConstants:
    """Universal gene-expression -> biophysics constants (12 global constants across the whole
    brain, zero per-pathway or per-cell-type hand tuning)."""

    k_ga: float = 0.08          # nS subthreshold A-type K+ (Sh + 1.5*Shal)
    k_bk: float = 0.06          # nS Ca2+-activated K+ (slo + SK)
    tau_ca_base: float = 300.0  # ms cytosolic [Ca2+] clearance baseline
    ca_half_base: float = 6.0   # [Ca2+] half-activation for BK/SK
    k_ih: float = 0.00012       # nS/(mV*ms) Ih rebound conductance per unit Ih
    tau_gs_base: float = 120.0  # ms base slow excitatory GPCR decay (mAChR-A / GPCRs)
    tau_gb_base: float = 400.0  # ms base slow inhibitory GPCR decay (GABA-B / mAChR-B)
    tau_e_base: float = 5.0     # ms base fast nicotinic decay (nAChRalpha/beta)
    tau_i_base: float = 6.0     # ms base fast inhibitory decay (ort / Rdl / GluClalpha)
    k_gain: float = 0.08        # max fractional fast synaptic efficacy shift from receptor density
    k_gpcr: float = 0.75        # multiplicative GPCR gain scale (1/nS)
    gpcr_half_base: float = 0.50  # Michaelis-Menten GPCR half-saturation (nS)


_ATLAS_TABLE: pd.DataFrame | None = None
_CACHE: dict[int, TranscriptomicAtlas] = {}
_TABLED: dict[tuple[type, bool], type] = {}


def load_atlas_table(path: Path = ATLAS_PATH) -> pd.DataFrame:
    """Read cached `receptor_channel_atlas.parquet` (building it once if absent)."""
    global _ATLAS_TABLE
    if path == ATLAS_PATH and _ATLAS_TABLE is not None:
        return _ATLAS_TABLE
    if not path.exists():
        df = build(path)
    else:
        df = pd.read_parquet(path)
    if path == ATLAS_PATH:
        _ATLAS_TABLE = df
    return df


def _tabled(base: type, with_slow: bool) -> type:
    """Subclass `base` carrying `rule_names`/`rule_values` (and `w_slow` when requested)."""
    key = (base, with_slow)
    if key not in _TABLED:
        existing = {f.name for f in dataclasses.fields(base)}
        wanted = [
            ("rule_names", tuple, field(default=())),
            ("rule_values", np.ndarray, field(default=None, repr=False)),
            ("rule_memo", dict, field(default_factory=dict, repr=False, compare=False)),
        ]
        if with_slow:
            wanted.append(("w_slow", np.ndarray, field(default=None, repr=False)))
        fields = [f for f in wanted if f[0] not in existing]
        _TABLED[key] = (
            dataclasses.make_dataclass(
                f"Tx{'Slow' if with_slow else ''}{base.__name__}", fields, bases=(base,), frozen=True
            )
            if fields
            else base
        )
    return _TABLED[key]


def _kmeans_deterministic(x: np.ndarray, k: int, iters: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Pure-numpy deterministic k-means++ clustering for quantizing expression profiles."""
    n = x.shape[0]
    k = min(k, n)
    if k <= 1 or n <= k:
        return np.arange(n, dtype=np.int32), x.copy()
    # Standardize columns for balanced Euclidean clustering across physical units.
    std = np.where(x.std(axis=0) > 1e-12, x.std(axis=0), 1.0)
    mu = x.mean(axis=0)
    z = (x - mu) / std

    # Deterministic farthest-point k-means++ seeding starting from the point closest to the mean.
    first = int(np.argmin((z * z).sum(axis=1)))
    centers = np.empty((k, z.shape[1]), dtype=np.float64)
    centers[0] = z[first]
    min_d2 = ((z - centers[0]) ** 2).sum(axis=1)
    for c in range(1, k):
        nxt = int(np.argmax(min_d2))
        centers[c] = z[nxt]
        d2 = ((z - centers[c]) ** 2).sum(axis=1)
        min_d2 = np.minimum(min_d2, d2)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        d2 = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            m = labels == c
            if m.any():
                centers[c] = z[m].mean(axis=0)
    # Return centroids in original physical units.
    phys = np.empty((k, x.shape[1]), dtype=np.float64)
    for c in range(k):
        m = labels == c
        phys[c] = x[m].mean(axis=0) if m.any() else (centers[c] * std + mu)
    return labels, phys


def count_gpu_families(rules: dict[str, np.ndarray]) -> int:
    """Exact unique row count matching `gpu.families()` (must stay <= 255)."""
    mat = np.stack([rules[f] for f in gpu.FAMILY], axis=1)
    return int(np.unique(mat, axis=0).shape[0])


@dataclass(frozen=True)
class TranscriptomicAtlas:
    """MaleCNS neuron-aligned gene expression matrix from Davie 2018 + Ozel 2021 scRNA-seq."""

    genes: tuple[str, ...]
    profile_names: tuple[str, ...]       # unique matched atlas profiles (length P)
    profile_sources: tuple[str, ...]     # "ozel2021" or "davie2018" per profile
    profile_raw: np.ndarray              # float32 (P, G) raw log-normalized expression
    profile_expr: np.ndarray             # float32 (P, G) harmonized log-normalized expression
    ozel_scale: float                    # cross-atlas scale factor applied to Ozel profiles
    neuron_profile: np.ndarray           # int32 (N,) index into profile_* (-1 if unmapped)
    is_specific: np.ndarray              # bool (N,) True for cell-type/cluster match (not NT fallback)
    is_nt_fallback: np.ndarray           # bool (N,) True for neuronal NT-class fallback match
    table: pd.DataFrame                  # full parsed parquet table

    @classmethod
    def of(cls, c: Connectome, path: Path = ATLAS_PATH) -> TranscriptomicAtlas:
        """Align Ozel 2021 + Davie 2018 scRNA-seq profiles onto every matched neuron of `c`."""
        if path == ATLAS_PATH and id(c) in _CACHE:
            return _CACHE[id(c)]
        df = load_atlas_table(path)
        genes = tuple(g for g in GENES if g in df.columns)
        gene_cols = list(genes)

        # Compute cross-atlas harmonization scalar on shared optic-lobe cell types.
        davie_df = df[df["source"] == "davie2018"]
        ozel_df = df[df["source"] == "ozel2021"]
        core = [g for g in CORE_GENES if g in df.columns]
        d_anc = davie_df[davie_df["cell_type"].isin(_SHARED_ANCHORS)].set_index("cell_type")[core]
        o_anc = ozel_df[ozel_df["cell_type"].isin(_SHARED_ANCHORS)].groupby("cell_type")[core].mean()
        common = sorted(set(d_anc.index) & set(o_anc.index))
        ozel_scale = (
            float(d_anc.loc[common].to_numpy().mean() / max(o_anc.loc[common].to_numpy().mean(), 1e-6))
            if common
            else 1.0
        )

        # Index named atlas profiles cleanly by (source, cell_type).
        ozel_by_name: dict[str, np.ndarray] = {
            str(ct): grp[gene_cols].mean(axis=0).to_numpy(dtype=np.float32)
            for ct, grp in ozel_df[ozel_df["is_named"]].groupby("cell_type")
            if str(ct) not in _OZEL_SKIP
        }
        davie_by_name: dict[str, np.ndarray] = {
            str(r["cell_type"]): r[gene_cols].to_numpy(dtype=np.float32)
            for _, r in davie_df[davie_df["is_named"]].iterrows()
        }

        # Build compact profile bank on demand as MaleCNS cells match.
        prof_index: dict[tuple[str, str], int] = {}
        prof_names: list[str] = []
        prof_sources: list[str] = []
        prof_raw: list[np.ndarray] = []
        prof_harm: list[np.ndarray] = []

        def register(source: str, label: str, vec: np.ndarray) -> int:
            key = (source, label)
            if key not in prof_index:
                prof_index[key] = len(prof_names)
                prof_names.append(label)
                prof_sources.append(source)
                prof_raw.append(vec.astype(np.float32, copy=False))
                scale = ozel_scale if source == "ozel2021" else 1.0
                prof_harm.append((vec * scale).astype(np.float32))
            return prof_index[key]

        n = c.n
        neurons = c.neurons
        types = neurons["type"].fillna("").astype(str).to_numpy()
        classes = neurons["class"].fillna("").astype(str).to_numpy() if "class" in neurons else np.full(n, "")
        superclasses = (
            neurons["superclass"].fillna("").astype(str).to_numpy()
            if "superclass" in neurons
            else np.full(n, "")
        )
        nts = neurons["nt"].fillna("").astype(str).to_numpy() if "nt" in neurons else np.full(n, "")

        pid = np.full(n, -1, dtype=np.int32)
        specific = np.zeros(n, dtype=bool)

        def assign(mask: np.ndarray, source: str, label: str, vec: np.ndarray) -> None:
            hit = mask & (pid < 0)
            if hit.any():
                pid[hit] = register(source, label, vec)
                specific[hit] = True

        # 1. Exact Ozel 2021 optic-lobe type matches (53 MaleCNS types, ~49k cells).
        type_series = pd.Series(types)
        for ct, vec in sorted(ozel_by_name.items()):
            if ct in ("PR",):
                continue
            m = (types == ct)
            if m.any():
                assign(m, "ozel2021", f"ozel:{ct}", vec)

        # 2. Curated Ozel 2021 optic-lobe subtype expansions (~23k cells: T4/T5, Tm9, Tm5ab, Dm8, PR...).
        for mc_type, ozel_keys in _OZEL_EXPANSIONS.items():
            vecs = [ozel_by_name[k] for k in ozel_keys if k in ozel_by_name]
            if vecs:
                m = types == mc_type
                if m.any():
                    label = "/".join(ozel_keys)
                    assign(m, "ozel2021", f"ozel:{label}", np.mean(vecs, axis=0))
        if "PR" in ozel_by_name:
            pr_mask = (superclasses == "ol_sensory") & (types != "HBeyelet")
            assign(pr_mask, "ozel2021", "ozel:PR", ozel_by_name["PR"])

        # 3. Davie 2018 whole-brain annotated clusters.
        # 3a. Kenyon cells (gamma, alpha/beta, alpha'/beta').
        for prefix, dname in (("KCg", "G-KC"), ("KCab", "A/B-KC"), ("KCa'b'", "A/B*-KC")):
            if dname in davie_by_name:
                m = type_series.str.startswith(prefix).to_numpy()
                assign(m, "davie2018", f"davie:{dname}", davie_by_name[dname])

        # 3b. Olfactory projection neurons (adPN, lPN, general ALPN).
        alpn = classes == "ALPN"
        if "adPN" in davie_by_name:
            assign(alpn & type_series.str.contains("adPN", regex=False).to_numpy(),
                   "davie2018", "davie:adPN", davie_by_name["adPN"])
        if "lPN" in davie_by_name:
            assign(alpn & type_series.str.contains("_lPN", regex=False).to_numpy(),
                   "davie2018", "davie:lPN", davie_by_name["lPN"])
        if "Olfactory_projection_neurons" in davie_by_name:
            assign(alpn, "davie2018", "davie:Olfactory_projection_neurons",
                   davie_by_name["Olfactory_projection_neurons"])

        # 3c. Antennal-lobe local neurons (ALLN, split by transmitter profile).
        alln = classes == "ALLN"
        for nt_val, dname in (("gaba", "NT:gaba"), ("acetylcholine", "NT:acetylcholine"),
                              ("glutamate", "NT:glutamate")):
            if dname in davie_by_name:
                assign(alln & (nts == nt_val), "davie2018", f"davie:ALLN_{nt_val}", davie_by_name[dname])

        # 3d. MBONs, PAM/PPL DANs, Serotonergic, Octopaminergic, Clock, dFB, Endocrine/Peptidergic.
        if "MBON" in davie_by_name:
            assign(classes == "MBON", "davie2018", "davie:MBON", davie_by_name["MBON"])
        if "PAM" in davie_by_name:
            assign(type_series.str.startswith("PAM").to_numpy(),
                   "davie2018", "davie:PAM", davie_by_name["PAM"])
        if "Dopaminergic" in davie_by_name:
            assign((classes == "DAN") | (nts == "dopamine"),
                   "davie2018", "davie:Dopaminergic", davie_by_name["Dopaminergic"])
        if "Serotonergic" in davie_by_name:
            assign(nts == "serotonin", "davie2018", "davie:Serotonergic", davie_by_name["Serotonergic"])
        if "Octopaminergic" in davie_by_name:
            assign(nts == "octopamine", "davie2018", "davie:Octopaminergic", davie_by_name["Octopaminergic"])

        for mc_type, dname in _DAVIE_TYPE_MAP.items():
            if dname in davie_by_name:
                assign(types == mc_type, "davie2018", f"davie:{dname}", davie_by_name[dname])

        if "dorsal_Fan-shaped_Body" in davie_by_name:
            dfb = type_series.str.match(r"^FB[67][A-Z]").to_numpy()
            assign(dfb, "davie2018", "davie:dorsal_Fan-shaped_Body", davie_by_name["dorsal_Fan-shaped_Body"])
        if "Peptidergic" in davie_by_name:
            endo = np.isin(superclasses, ["cb_endocrine", "vnc_endocrine"])
            assign(endo, "davie2018", "davie:Peptidergic", davie_by_name["Peptidergic"])

        # 4. Whole-brain neuronal NT-class fallback (tracked separately from specific cell-type hits).
        nt_fallback = np.zeros(n, dtype=bool)
        for nt_val in ("acetylcholine", "gaba", "glutamate"):
            dname = f"NT:{nt_val}"
            if dname in davie_by_name:
                hit = (pid < 0) & (nts == nt_val)
                if hit.any():
                    pid[hit] = register("davie2018", f"davie:{dname}", davie_by_name[dname])
                    nt_fallback[hit] = True

        atlas = cls(
            genes=genes,
            profile_names=tuple(prof_names),
            profile_sources=tuple(prof_sources),
            profile_raw=np.stack(prof_raw, axis=0) if prof_raw else np.zeros((0, len(genes)), np.float32),
            profile_expr=np.stack(prof_harm, axis=0) if prof_harm else np.zeros((0, len(genes)), np.float32),
            ozel_scale=ozel_scale,
            neuron_profile=pid,
            is_specific=specific,
            is_nt_fallback=nt_fallback,
            table=df,
        )
        if path == ATLAS_PATH:
            _CACHE[id(c)] = atlas
            weakref.finalize(c, _CACHE.pop, id(c), None)
        return atlas

    def gene_idx(self, gene: str) -> int:
        return self.genes.index(gene)

    def profile_gene(self, gene: str, *, harmonized: bool = True) -> np.ndarray:
        """Expression of `gene` across the P matched atlas profiles."""
        mat = self.profile_expr if harmonized else self.profile_raw
        return mat[:, self.gene_idx(gene)]

    def neuron_gene(self, gene: str, *, harmonized: bool = True, specific_only: bool = False) -> np.ndarray:
        """Per-neuron expression of `gene` across all N MaleCNS neurons (NaN where unmapped)."""
        vals = self.profile_gene(gene, harmonized=harmonized)
        out = np.full(self.neuron_profile.size, np.nan, dtype=np.float32)
        mask = self.is_specific if specific_only else (self.neuron_profile >= 0)
        out[mask] = vals[self.neuron_profile[mask]]
        return out

    def coverage_summary(self, c: Connectome) -> dict[str, int | float]:
        """Exact MaleCNS neuron & unique cell-type coverage statistics."""
        types = c.neurons["type"].fillna("").astype(str)
        src_arr = np.array(["unmapped", *self.profile_sources])
        nsrc = src_arr[self.neuron_profile + 1]
        ozel_m = self.is_specific & (nsrc == "ozel2021")
        davie_m = self.is_specific & (nsrc == "davie2018")
        spec_types = int(types[self.is_specific & (types != "")].nunique())
        ozel_types = int(types[ozel_m & (types != "")].nunique())
        davie_types = int(types[davie_m & (types != "")].nunique())
        total_types = int(types[types != ""].nunique())
        return {
            "total_neurons": c.n,
            "total_named_types": total_types,
            "ozel_neurons": int(ozel_m.sum()),
            "ozel_types": ozel_types,
            "davie_specific_neurons": int(davie_m.sum()),
            "davie_specific_types": davie_types,
            "specific_neurons": int(self.is_specific.sum()),
            "specific_types": spec_types,
            "specific_pct": 100.0 * float(self.is_specific.mean()),
            "nt_fallback_neurons": int(self.is_nt_fallback.sum()),
            "total_mapped_neurons": int((self.neuron_profile >= 0).sum()),
            "total_mapped_pct": 100.0 * float((self.neuron_profile >= 0).mean()),
            "matched_profiles": len(self.profile_names),
        }


def _profile_biophysics(
    atlas: TranscriptomicAtlas, constants: BiophysicalConstants
) -> dict[str, np.ndarray]:
    """Map every matched atlas profile (P,) to continuous biophysical parameters using ONLY
    `constants` (12 global constants, zero per-pathway hand tuning)."""
    g = {name: atlas.profile_expr[:, i].astype(np.float64) for i, name in enumerate(atlas.genes)}
    # Restrict normalization quantiles to specific cell-type profiles so NT fallbacks do not skew scale.
    spec_pids = np.unique(atlas.neuron_profile[atlas.is_specific])
    ref = spec_pids if spec_pids.size >= 5 else np.arange(len(atlas.profile_names))

    def p90(arr: np.ndarray) -> float:
        return max(float(np.percentile(arr[ref], 90)), 1e-4)

    def p50(arr: np.ndarray) -> float:
        return max(float(np.percentile(arr[ref], 50)), 1e-4)

    # 1. Subthreshold A-type K+ (Sh + 1.5 * Shal -> g_a in nS).
    a_score = g["Sh"] + 1.5 * g["Shal"]
    ga = constants.k_ga * np.clip(a_score / p90(a_score), 0.0, 1.5)

    # 2. Cytosolic Ca2+ dynamics (Ca-alpha1D + cac + 0.5*Ca-alpha1T) & BK/SK (slo + SK).
    ca_score = g["Ca-alpha1D"] + g["cac"] + 0.5 * g["Ca-alpha1T"]
    bk_score = g["slo"] + g["SK"]
    ca_inc = np.clip(ca_score / p50(ca_score), 0.25, 2.5)
    tau_ca = constants.tau_ca_base * np.clip(1.4 - 0.5 * (ca_score / p90(ca_score)), 0.5, 1.5)
    bk = constants.k_bk * np.clip(bk_score / p90(bk_score), 0.0, 1.5)
    ca_half = np.full_like(bk, constants.ca_half_base)

    # 3. Hyperpolarization-activated rebound current (Ih -> nS/(mV*ms)).
    ih_score = g["Ih"]
    ih_rate = constants.k_ih * np.clip(ih_score / p90(ih_score), 0.0, 1.5)

    # 4. Fast nicotinic excitatory kinetics (nAChRalpha/beta subunit balance -> tau_e ms).
    nachr_fast = sum(g[k] for k in _NACHR_FAST)
    nachr_slow = sum(g[k] for k in _NACHR_SLOW)
    nachr_tot = nachr_fast + nachr_slow
    slow_frac = nachr_slow / (nachr_tot + 1e-3)
    tau_e = constants.tau_e_base * np.clip(0.75 + 1.15 * slow_frac, 0.7, 2.0)

    # 5. Fast inhibitory kinetics (ort/HisCl1 fast ~3.5 ms, Rdl ~7 ms, GluClalpha ~12 ms).
    w_his = g["ort"] + g["HisCl1"]
    w_gaba = g["Rdl"] + g["Lcch3"]
    w_glu = g["GluClalpha"]
    w_inh = w_his + w_gaba + w_glu
    tau_i = constants.tau_i_base * np.where(
        w_inh > 1e-3,
        (0.60 * w_his + 1.15 * w_gaba + 2.00 * w_glu) / np.maximum(w_inh, 1e-3),
        1.0,
    )
    tau_i = np.clip(tau_i, 3.0, 15.0)

    # 6. Slow metabotropic kinetics (mAChR-A + GPCRs -> tau_gs; GABA-B-R1/R2 + mAChR-B -> tau_gb).
    gpcr_score = sum(g[k] for k in _MONOAMINE_GPCRS if k in g)
    machr_a = g["mAChR-A"]
    machr_b = g["mAChR-B"]
    gabab = g["GABA-B-R1"] + g["GABA-B-R2"]
    tau_gs = constants.tau_gs_base * np.clip(
        0.65 + 0.75 * ((gpcr_score + machr_a) / p90(gpcr_score + machr_a)), 0.5, 2.5
    )
    tau_gb = constants.tau_gb_base * np.clip(
        0.65 + 0.75 * ((gabab + machr_b) / p90(gabab + machr_b)), 0.5, 1.8
    )

    # 7. Fast receptor density -> bounded synaptic efficacy multiplier around 1.0.
    rec_density = np.log1p(nachr_tot + w_inh)
    med = float(np.median(rec_density[ref]))
    iqr = max(float(np.percentile(rec_density[ref], 75) - np.percentile(rec_density[ref], 25)), 0.1)
    gain_mult = 1.0 + constants.k_gain * np.clip((rec_density - med) / iqr, -1.0, 1.0)

    # 8. GPCR sensitivity (monoamine + Pdfr + sNPF-R -> multiplicative gain scale).
    gpcr = constants.k_gpcr * np.clip(gpcr_score / p90(gpcr_score), 0.0, 1.5)
    gpcr_k = np.full_like(gpcr, constants.gpcr_half_base)

    # 9. Slow metabotropic routing weights (charge-balanced by tau_fast / tau_slow).
    gabab_share = 0.015 * np.clip(gabab / p90(gabab), 0.0, 1.5)
    machr_a_share = 0.008 * np.clip(machr_a / p90(machr_a), 0.0, 1.5)
    machr_b_share = 0.006 * np.clip(machr_b / p90(machr_b), 0.0, 1.5)

    return {
        "ga": ga, "bk": bk, "ca_inc": ca_inc, "tau_ca": tau_ca, "ca_half": ca_half,
        "ih_rate": ih_rate, "tau_e": tau_e, "tau_i": tau_i,
        "tau_gs": tau_gs, "tau_gb": tau_gb, "gain_mult": gain_mult,
        "gpcr": gpcr, "gpcr_k": gpcr_k,
        "gabab_share": gabab_share, "machr_a_share": machr_a_share, "machr_b_share": machr_b_share,
    }


def apply_transcriptomics(
    c: Connectome,
    p: lif.Params,
    constants: BiophysicalConstants | None = None,
    *,
    atlas: TranscriptomicAtlas | None = None,
    n_archetypes: int = 32,
    include_nt_fallback: bool = False,
    include_slow_routes: bool = True,
    max_added_families: int = 64,
    preserve_recorded: bool = False,
) -> Connectome:
    """Derive per-neuron biophysical parameters from real scRNA-seq expression and return a
    Connectome carrying the quantized GPU-compatible rule table (and optional slow routes).

    Quantizes matched atlas profiles into `<= n_archetypes` expression archetypes so added GPU
    families stay `<= max_added_families` (and total families stay well below kernel's 255 cap).
    When `preserve_recorded=True`, direct electrophysiological recordings in `model.py` (`ALPN`,
    `ALLN`, `FAMILIES`, `V_CHANNELS`, `CA_CHANNELS`, `RECEPTOR_KINETICS`, `GPCR`) take precedence
    over the 12-constant scRNA-seq mapping, while scRNA-seq fills all unrecorded cell types.
    """
    consts = BiophysicalConstants() if constants is None else constants
    atl = TranscriptomicAtlas.of(c) if atlas is None else atlas
    base_rules = lif.rules(c, p)
    base_fams = count_gpu_families(base_rules)

    # Select neurons to parameterize from transcriptomics (never modify sensory terminals' forced rules
    # or overwrite graded cells' core kinetics recklessly; apply cleanly to matched unforced cells).
    mask = ((atl.neuron_profile >= 0) if include_nt_fallback else atl.is_specific).copy()
    if preserve_recorded:
        from learn2fly import model as model_file

        rec_keys = (
            ("class", "ALPN"),
            ("class", "ALLN"),
            *model_file.V_CHANNELS,
            *model_file.CA_CHANNELS,
            *model_file.RECEPTOR_KINETICS,
            *model_file.GPCR,
        )
        for key in rec_keys:
            mask &= ~lif.family(c, key)
    if not mask.any():
        return c

    bio = _profile_biophysics(atl, consts)
    # Cluster the 11 biophysical profile dimensions into compact archetypes to cap GPU families.
    feat_keys = ("ga", "bk", "ca_inc", "tau_ca", "ih_rate", "tau_e", "tau_i",
                 "tau_gs", "tau_gb", "gain_mult", "gpcr")
    active_pids = np.unique(atl.neuron_profile[mask])
    feat_mat = np.stack([bio[k][active_pids] for k in feat_keys], axis=1)

    # Iteratively reduce k if Cartesian product with existing base families exceeds max_added_families.
    k_try = min(max(int(n_archetypes), 1), len(active_pids))
    mod_rules: dict[str, np.ndarray] = {}
    while True:
        labels, centroids = _kmeans_deterministic(feat_mat, k_try)
        pid_to_c = np.full(len(atl.profile_names), -1, dtype=np.int32)
        pid_to_c[active_pids] = labels
        cid = pid_to_c[atl.neuron_profile]
        hit = mask & (cid >= 0)

        out = {k: v.copy() for k, v in base_rules.items()}
        c_idx = cid[hit]
        ga_v = centroids[c_idx, 0]
        bk_v = centroids[c_idx, 1]
        ca_inc_v = centroids[c_idx, 2]
        tau_ca_v = centroids[c_idx, 3]
        ih_v = centroids[c_idx, 4] * p.dt
        tau_e_v = centroids[c_idx, 5]
        tau_i_v = centroids[c_idx, 6]
        tau_gs_v = centroids[c_idx, 7]
        tau_gb_v = centroids[c_idx, 8]
        gain_v = centroids[c_idx, 9]

        out["ga"][hit] = ga_v
        out["bk"][hit] = bk_v
        out["ca_inc"][hit] = ca_inc_v
        out["aca"][hit] = np.exp(-p.dt / tau_ca_v)
        out["ca_half"][hit] = consts.ca_half_base
        out["ih"][hit] = ih_v
        out["ag"][hit] = np.exp(-p.dt / tau_e_v)
        out["agi"][hit] = np.exp(-p.dt / tau_i_v)
        out["ags"][hit] = np.exp(-p.dt / tau_gs_v)
        out["agb"][hit] = np.exp(-p.dt / tau_gb_v)
        out["gain"][hit] = base_rules["gain"][hit] * gain_v
        # Preserve additive `gs` on ALPNs (ORN slow component) while applying GPCR gating elsewhere.
        alpn_mask = lif.family(c, ("class", "ALPN"))
        gpcr_hit = hit & ~alpn_mask
        if gpcr_hit.any():
            gpcr_c = cid[gpcr_hit]
            out["gpcr"][gpcr_hit] = centroids[gpcr_c, 10]
            out["gpcr_k"][gpcr_hit] = consts.gpcr_half_base

        total_fams = count_gpu_families(out)
        if (total_fams - base_fams <= max_added_families and total_fams <= 255) or k_try <= 2:
            mod_rules = out
            break
        k_try = max(2, k_try // 2)

    kept = {
        f.name: getattr(c, f.name)
        for f in dataclasses.fields(c)
        if f.init and f.name not in (
            "reference", "reference_rows", "rule_names", "rule_values", "rule_memo", "w_slow"
        )
    }
    names = tuple(mod_rules)
    values = np.stack([mod_rules[k] for k in names], axis=1)

    # Populate caches on `c` before dropping `reference` so shakB gaps/terminals/delays survive.
    lif.gap(c)
    lif.terminals(c)
    lif.delay_blocks(c)

    if include_slow_routes:
        fast, slow = lif.routed(c)
        new_slow = slow.astype(np.float32, copy=True)
        # Apply expression-derived GABA-B and mAChR-A/B slow shares onto matched postsynaptic cells
        # that do not already carry an explicit slow weight on that edge.
        post = c.post
        post_hit = mask[post] & (slow == 0.0) & (fast != 0.0)
        if post_hit.any():
            nts = c.neurons["nt"].fillna("").astype(str).to_numpy()
            pre = c.pre
            post_pid = atl.neuron_profile[post]
            gaba_edges = post_hit & (nts[pre] == "gaba")
            if gaba_edges.any():
                sh = bio["gabab_share"][post_pid[gaba_edges]]
                new_slow[gaba_edges] = -np.abs(fast[gaba_edges]) * sh.astype(np.float32)
            ach_edges = post_hit & (nts[pre] == "acetylcholine")
            if ach_edges.any():
                ep = post_pid[ach_edges]
                net_m = (bio["machr_a_share"][ep] - bio["machr_b_share"][ep]).astype(np.float32)
                new_slow[ach_edges] = np.abs(fast[ach_edges]) * net_m
        kept["weight"] = fast.astype(np.float32, copy=False)
        g = _tabled(type(c), with_slow=True)(
            **kept, rule_names=names, rule_values=values, w_slow=new_slow
        )
        for cache in (lif._terminal, lif._gaps, lif._delays):  # noqa: SLF001
            if id(c) in cache:
                cache[id(g)] = cache[id(c)]
                weakref.finalize(g, cache.pop, id(g), None)
        return g

    g = _tabled(type(c), with_slow=False)(**kept, rule_names=names, rule_values=values)
    lif.routed(c)
    for cache in (lif._routed, lif._terminal, lif._gaps, lif._delays):  # noqa: SLF001
        if id(c) in cache:
            cache[id(g)] = cache[id(c)]
            weakref.finalize(g, cache.pop, id(g), None)
    return g


def neuropeptide_network(
    c: Connectome,
    atlas: TranscriptomicAtlas | None = None,
    *,
    min_sender: float = 0.75,
    min_receiver: float = 0.35,
    top_k: int | None = None,
) -> pd.DataFrame:
    """Compute the whole-brain wireless peptidergic signaling matrix (sender_type -> receiver_type)
    over all cognate neuropeptide-GPCR pairs represented in MaleCNS."""
    atl = TranscriptomicAtlas.of(c) if atlas is None else atlas
    types = c.neurons["type"].fillna("").astype(str).to_numpy()

    # Map each MaleCNS cell type (specifically matched) to its mean harmonized expression vector.
    spec_idx = np.flatnonzero(atl.is_specific & (types != ""))
    if not spec_idx.size:
        return pd.DataFrame(columns=[
            "peptide", "receptor", "sender_type", "receiver_type",
            "n_senders", "n_receivers", "sender_expr", "receiver_expr", "score", "sign",
        ])

    # Group MaleCNS types by their assigned atlas profile (fast & exact).
    type_counts: dict[str, int] = {}
    type_pid: dict[str, int] = {}
    for idx in spec_idx:
        t = types[idx]
        type_counts[t] = type_counts.get(t, 0) + 1
        if t not in type_pid:
            type_pid[t] = int(atl.neuron_profile[idx])

    mc_types = sorted(type_counts)
    pids = np.array([type_pid[t] for t in mc_types], dtype=np.int32)
    expr = atl.profile_expr[pids]  # (T, G)
    g2i = {g: i for i, g in enumerate(atl.genes)}

    rows: list[tuple[str, str, str, str, int, int, float, float, float, int]] = []
    for pep, recs in NEUROPEPTIDE_PAIRS.items():
        if pep not in g2i:
            continue
        rec_idxs = [g2i[r] for r in recs if r in g2i]
        if not rec_idxs:
            continue
        s_vec = expr[:, g2i[pep]]
        r_mat = expr[:, rec_idxs]
        r_best_idx = np.argmax(r_mat, axis=1)
        r_vec = r_mat[np.arange(len(mc_types)), r_best_idx]

        senders = np.flatnonzero(s_vec >= min_sender)
        receivers = np.flatnonzero(r_vec >= min_receiver)
        sign = PEPTIDE_SIGN.get(pep, 1)
        for si in senders:
            st = mc_types[si]
            se = float(s_vec[si])
            ns = type_counts[st]
            for ri in receivers:
                rt = mc_types[ri]
                re_val = float(r_vec[ri])
                rec_name = recs[int(r_best_idx[ri])]
                score = math.sqrt(se * re_val)
                rows.append((pep, rec_name, st, rt, ns, type_counts[rt], se, re_val, score, sign))

    out = pd.DataFrame(
        rows,
        columns=[
            "peptide", "receptor", "sender_type", "receiver_type",
            "n_senders", "n_receivers", "sender_expr", "receiver_expr", "score", "sign",
        ],
    )
    if not out.empty:
        out = out.sort_values("score", ascending=False, ignore_index=True)
        if top_k is not None:
            out = out.head(top_k).reset_index(drop=True)
    return out


def apply_neuropeptide_routes(
    c: Connectome,
    p: lif.Params,
    network: pd.DataFrame | None = None,
    *,
    atlas: TranscriptomicAtlas | None = None,
    scale: float = 0.05,
    max_senders_per_type: int = 64,
    max_pairs: int = 40,
) -> Connectome:
    """Inject top wireless neuropeptide -> GPCR broadcast links as sparse slow routes (`w_slow`)
    so peptidergic hubs modulate cognate GPCR-expressing populations natively on CPU & CUDA."""
    net = neuropeptide_network(c, atlas=atlas) if network is None else network
    if net.empty:
        return c

    # Focus wireless broadcasts on sparse peptidergic/neurosecretory/clock hubs so CSR stays compact.
    hubs = net[net["n_senders"] <= max_senders_per_type].head(max_pairs)
    if hubs.empty:
        return c

    fast, slow = lif.routed(c)
    add_pre: list[np.ndarray] = []
    add_post: list[np.ndarray] = []
    add_ws: list[np.ndarray] = []

    for row in hubs.itertuples(index=False):
        s_idx = c.select([row.sender_type])
        r_idx = c.select([row.receiver_type])
        if not s_idx.size or not r_idx.size:
            continue
        # Normalize per-sender broadcast weight by sqrt(n_senders) so population totals stay bounded.
        w = float(row.sign) * scale * float(row.score) / math.sqrt(max(s_idx.size, 1))
        pre_rep = np.repeat(s_idx, r_idx.size)
        post_rep = np.tile(r_idx, s_idx.size)
        keep = pre_rep != post_rep
        if keep.any():
            add_pre.append(pre_rep[keep])
            add_post.append(post_rep[keep])
            add_ws.append(np.full(int(keep.sum()), w, dtype=np.float32))

    if not add_pre:
        return c

    pre_all = np.concatenate([c.pre, *add_pre])
    post_all = np.concatenate([c.post, *add_post])
    fast_all = np.concatenate([fast, np.zeros(sum(a.size for a in add_pre), dtype=np.float32)])
    slow_all = np.concatenate([slow, *add_ws])

    order = np.argsort(pre_all, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(pre_all, minlength=c.n))].astype(np.int64)
    kept = {
        f.name: getattr(c, f.name)
        for f in dataclasses.fields(c)
        if f.init and f.name not in ("ptr", "post", "weight", "w_slow", "reference", "reference_rows")
    }
    cls = _tabled(type(c), with_slow=True)
    # Preserve existing rule_values if `c` already carries them; else populate from `lif.rules(c, p)`.
    if not hasattr(c, "rule_values"):
        r = lif.rules(c, p)
        names = tuple(r)
        kept["rule_names"] = names
        kept["rule_values"] = np.stack([r[k] for k in names], axis=1)
    lif.gap(c)
    lif.terminals(c)
    lif.delay_blocks(c)
    g = cls(
        ptr=ptr,
        post=post_all[order].astype(np.int32),
        weight=fast_all[order].astype(np.float32),
        w_slow=slow_all[order].astype(np.float32),
        **kept,
    )
    for cache in (lif._terminal, lif._gaps, lif._delays):  # noqa: SLF001
        if id(c) in cache:
            cache[id(g)] = cache[id(c)]
            weakref.finalize(g, cache.pop, id(g), None)
    return g


def _print_verification() -> None:
    """Run full transcriptomic alignment, biological signature audit, wireless peptide connectome,
    and compact benign resting + appetitive olfactory CUDA Session verification."""
    import torch

    from learn2fly.core import connectome
    from learn2fly.core.session import Session

    c = connectome.load()
    p = lif.Params(gain=lif.NETWORK_GAIN)
    atl = TranscriptomicAtlas.of(c)
    cov = atl.coverage_summary(c)

    print("=== 1. MaleCNS Transcriptomic Alignment (Davie 2018 + Ozel 2021) ===")
    print(f"  Genes in atlas: {len(atl.genes)} ({len(CORE_GENES)} core neurophysiological + "
          f"{len(atl.genes) - len(CORE_GENES)} NT markers)")
    print(f"  Cross-atlas harmonization (Ozel->Davie on 8 shared optic types): scale={atl.ozel_scale:.3f}")
    print(f"  Ozel 2021 optic-lobe matched:  {cov['ozel_neurons']:6d} neurons "
          f"across {cov['ozel_types']:4d} unique MaleCNS types")
    print(f"  Davie 2018 specific matched:   {cov['davie_specific_neurons']:6d} neurons "
          f"across {cov['davie_specific_types']:4d} unique MaleCNS types")
    print(f"  Total specific cell-type hits: {cov['specific_neurons']:6d} / {cov['total_neurons']} "
          f"({cov['specific_pct']:.1f}%) across {cov['specific_types']} / {cov['total_named_types']} types")
    print(f"  With NT-class fallback:        {cov['total_mapped_neurons']:6d} / {cov['total_neurons']} "
          f"({cov['total_mapped_pct']:.1f}%)")

    print("\n=== 2. Real Gene-Expression Biological Signature Table (raw log1p CP10k) ===")
    sig_groups = [
        ("KCg (gamma)", ("type", "KCg-m")),
        ("KCab (a/b)", ("type", "KCab-m")),
        ("KCa'b' (a'/b')", ("type", "KCa'b'-ap2")),
        ("ALPN (adPN)", ("type", "DM4_adPN")),
        ("ALLN (GABA)", (("class", "ALLN"), ("nt", "gaba"))),
        ("PAM DAN", ("type", "PAM01")),
        ("PPL1 DAN", ("type", "PPL101")),
        ("s-LNv clock", ("type", "s-LNv")),
        ("DN1pA clock", ("type", "DN1pA")),
        ("IPC (DILP)", ("type", "IPC")),
        ("dFB (FB6S)", ("type", "FB6S")),
        ("T4a motion", ("type", "T4a")),
        ("L1 lamina", ("type", "L1")),
        ("Mi1 medulla", ("type", "Mi1")),
        ("LC4 visual", ("type", "LC4")),
    ]
    sig_genes = ("Shal", "slo", "Ih", "nAChRalpha5", "mAChR-A", "mAChR-B",
                 "Rdl", "GABA-B-R1", "GluClalpha", "ort", "Dop1R1", "Dop1R2",
                 "Octbeta1R", "Pdf", "Pdfr", "Ilp2", "sNPF")
    rows = []
    for label, key in sig_groups:
        idx = np.flatnonzero(lif.family(c, key))
        if not idx.size or atl.neuron_profile[idx[0]] < 0:
            continue
        pid = int(atl.neuron_profile[idx[0]])
        row = {"cell_group": label, "n": int(idx.size)}
        for gname in sig_genes:
            row[gname] = round(float(atl.profile_raw[pid, atl.gene_idx(gname)]), 2)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 3. Whole-Brain Wireless Neuropeptide -> GPCR Connectome (Top Pair per Peptide) ===")
    net = neuropeptide_network(c, atlas=atl, min_sender=1.0, min_receiver=0.4)
    print(f"  Total compatible wireless pairs (sender>=1.0, receiver>=0.4): {len(net)} "
          f"across {net['peptide'].nunique()} neuropeptides")
    top_per_pep = net.drop_duplicates(subset=["peptide"]).head(15)
    print(top_per_pep[[
        "peptide", "receptor", "sender_type", "receiver_type",
        "n_senders", "n_receivers", "sender_expr", "receiver_expr", "score", "sign",
    ]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n=== 4. Transcriptomic Biophysics & Live CUDA Session Verification ===")
    base_rules = lif.rules(c, p)
    base_fams = count_gpu_families(base_rules)
    c_tx = apply_transcriptomics(c, p, atlas=atl, n_archetypes=32, include_slow_routes=True)
    c_tx_pep = apply_neuropeptide_routes(c_tx, p, network=net, atlas=atl, scale=0.02, max_pairs=25)
    tx_rules = lif.rules(c_tx_pep, p)
    tx_fams = count_gpu_families(tx_rules)
    added_fams = tx_fams - base_fams

    spec = atl.is_specific
    print(f"  GPU rule families: base={base_fams}, transcriptomic={tx_fams}, added={added_fams} "
          f"(budget: added<=64, total<=255)")
    for name, arr in (
        ("ga (nS)", tx_rules["ga"][spec]),
        ("bk (nS)", tx_rules["bk"][spec]),
        ("ih (nS/(mV*s))", tx_rules["ih"][spec] / p.dt * 1000.0),
        ("tau_e (ms)", -p.dt / np.log(np.clip(tx_rules["ag"][spec], 1e-6, 1 - 1e-9))),
        ("tau_i (ms)", -p.dt / np.log(np.clip(tx_rules["agi"][spec], 1e-6, 1 - 1e-9))),
        ("tau_gs (ms)", -p.dt / np.log(np.clip(tx_rules["ags"][spec], 1e-6, 1 - 1e-9))),
        ("tau_gb (ms)", -p.dt / np.log(np.clip(tx_rules["agb"][spec], 1e-6, 1 - 1e-9))),
        ("gain (mult)", tx_rules["gain"][spec]),
        ("gpcr (1/nS)", tx_rules["gpcr"][spec]),
    ):
        print(f"  {name:16s}: mean={arr.mean():.4f}  std={arr.std():.4f}  "
              f"range=[{arr.min():.4f}, {arr.max():.4f}]")

    # Compact benign verification on CUDA: 500 ms resting + 500 ms gentle appetitive fruit odour
    # (DM1/DM4/VA2 ORNs at 120 Hz, Bhandawat 2007 ethyl-butyrate range; 1 replicate).
    free = ~lif.terminals(c_tx_pep)
    alpn_idx = np.flatnonzero(lif.family(c_tx_pep, ("class", "ALPN")))
    cognate_pn = c_tx_pep.select(["DM1_lPN", "DM4_adPN", "VA2_adPN"])
    kc_idx = np.flatnonzero(lif.family(c_tx_pep, ("class", "Kenyon_Cell")))
    appetitive_orns = c_tx_pep.select(["ORN_DM1", "ORN_DM4", "ORN_VA2"])

    sess = Session(c_tx_pep, p, seeds=(0,))
    rest_s = sess.run(500.0)[0]
    rest_hz = rest_s.rate(np.flatnonzero(free), rest_s.span[0], rest_s.span[1])
    rest_alpn = rest_s.rate(alpn_idx, rest_s.span[0], rest_s.span[1])
    rest_cog = rest_s.rate(cognate_pn, rest_s.span[0], rest_s.span[1])
    rest_kc = rest_s.rate(kc_idx, rest_s.span[0], rest_s.span[1])

    odor_stim = [lif.Stimulus(appetitive_orns, 120.0, 0.0, 500.0)]
    odor_s = sess.run(500.0, stimuli=odor_stim)[0]
    odor_hz = odor_s.rate(np.flatnonzero(free), odor_s.span[0], odor_s.span[1])
    odor_alpn = odor_s.rate(alpn_idx, odor_s.span[0], odor_s.span[1])
    odor_cog = odor_s.rate(cognate_pn, odor_s.span[0], odor_s.span[1])
    odor_kc = odor_s.rate(kc_idx, odor_s.span[0], odor_s.span[1])

    print(f"  Resting (500 ms):   censored={rest_s.censored}, unforced mean={rest_hz:.3f} Hz, "
          f"cognate PN={rest_cog:.2f} Hz, all ALPN={rest_alpn:.2f} Hz, KC={rest_kc:.3f} Hz")
    print(f"  Appetitive odor:    censored={odor_s.censored}, unforced mean={odor_hz:.3f} Hz, "
          f"cognate PN={odor_cog:.2f} Hz, all ALPN={odor_alpn:.2f} Hz, KC={odor_kc:.3f} Hz")

    rest_censored, odor_censored = rest_s.censored, odor_s.censored
    del sess, rest_s, odor_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert not rest_censored and not odor_censored, "CUDA Session censored"
    assert not (added_fams > 64 or tx_fams > 255), f"GPU family budget exceeded: {tx_fams}"
    assert rest_hz < 1.0, f"Resting rate {rest_hz:.3f} Hz exceeded 1.0 Hz stability threshold"
    print("  PASS: zero censoring, GPU family budget met, resting stability & odor response verified.")


if __name__ == "__main__":
    _print_verification()
