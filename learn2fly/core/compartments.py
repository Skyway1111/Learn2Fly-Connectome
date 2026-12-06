"""Real 3D EM multi-compartment cable neurons on the native Connectome and CUDA kernel.

Expands multi-arbor MaleCNS neurons (`compartments.parquet` + `compartment_nodes.parquet`) into
neuropil compartments connected by physics-derived ohmic axial conductances (`g_axial` in nS)
routed through `lif.gap` — running natively and bit-identically on both CPU (`lif`) and CUDA
(`gpu` / `Session`) with zero kernel edits.
"""

from __future__ import annotations

import dataclasses
import gc
import time
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.build.build_compartments import malecns_dir
from learn2fly.core import connectome, gpu, lif, session

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome

# Calibrated to Drosophila neurite axial resistivity R_i ~ 100-200 Ohm*cm, diameter 0.3-1.0 um
# (g_axial = g0 / max(d_um / lambda_um, 0.25) -> ~0.3-2.5 nS across intra-brain arbors).
AXIAL_G0_NS = 0.65
AXIAL_LAMBDA_UM = 60.0
AXIAL_MIN_RATIO = 0.25
PASSIVE_VTH_OFFSET_MV = 1000.0


def axial_conductance(
    d_um: float | np.ndarray,
    *,
    g0: float = AXIAL_G0_NS,
    lambda_um: float = AXIAL_LAMBDA_UM,
    min_ratio: float = AXIAL_MIN_RATIO,
) -> float | np.ndarray:
    """Ohmic axial coupling conductance (nS) between sibling arbors separated by `d_um` (um)."""
    ratio = np.maximum(np.asarray(d_um, dtype=np.float64) / lambda_um, min_ratio)
    g = g0 / ratio
    return float(g) if np.ndim(d_um) == 0 else g.astype(np.float32)


def _merge_and_register_gaps(
    c: Connectome,
    axial_u: np.ndarray,
    axial_v: np.ndarray,
    axial_g: np.ndarray,
    *,
    source: Connectome | None = None,
) -> None:
    """Merge bidirectional axial conductances into `lif._gaps[id(c)]`, preserving biological gaps."""
    base_ptr, base_partner, base_g, base_sp = lif.gap(c if source is None else source)
    n_src = c.n if source is None else source.n
    directed: dict[tuple[int, int], list[float]] = {}
    if base_partner.size:
        base_i = np.repeat(np.arange(n_src, dtype=np.int32), np.diff(base_ptr))
        for i, j, g, sp in zip(
            base_i.tolist(), base_partner.tolist(), base_g.tolist(), base_sp.tolist(), strict=True
        ):
            directed[(i, j)] = [g, sp]
    for u, v, g_ax in zip(axial_u.tolist(), axial_v.tolist(), axial_g.tolist(), strict=True):
        if u == v or g_ax <= 0.0:
            continue
        for a, b in ((u, v), (v, u)):
            entry = directed.get((a, b))
            if entry is None:
                directed[(a, b)] = [g_ax, 0.0]
            else:
                entry[0] += g_ax
    if directed:
        i = np.array([k[0] for k in directed], dtype=np.int64)
        j = np.array([k[1] for k in directed], dtype=np.int64)
        g = np.array([v[0] for v in directed.values()], dtype=np.float32)
        sp = np.array([v[1] for v in directed.values()], dtype=np.float32)
        order = np.lexsort((j, i))
        ptr = np.searchsorted(i[order], np.arange(c.n + 1)).astype(np.int32)
        gap_csr = (ptr, j[order].astype(np.int32), g[order], sp[order])
    else:
        gap_csr = (
            np.zeros(c.n + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )
    key = tuple(sorted(lif.GAP.items(), key=repr))
    if id(c) not in lif._gaps:
        weakref.finalize(c, lif._gaps.pop, id(c), None)
    lif._gaps[id(c)] = (key, gap_csr)
    lif._delays.pop(id(c), None)


@dataclass(frozen=True)
class MultiCompartmentModel:
    """Expanded multi-compartment connectome with parent maps, cable geometry and axial gaps."""

    connectome: Connectome
    base_n: int
    parent_of: np.ndarray  # int32 [n_mc], original neuron index for every node
    comp_name: np.ndarray  # object [n_mc], canonical arbor name or "" for unsplit cells
    axial_u: np.ndarray  # int32 [e_ax], undirected axial cable endpoints
    axial_v: np.ndarray  # int32 [e_ax]
    axial_g: np.ndarray  # float32 [e_ax], ohmic conductance (nS)
    axial_d_um: np.ndarray  # float32 [e_ax], 3D inter-compartment distance (um)
    nodes: pd.DataFrame  # per-compartment metadata for all split neurons
    _by_body: dict[int, dict[str, int]]
    _by_parent: dict[int, dict[str, int]]

    @property
    def n_added(self) -> int:
        return self.connectome.n - self.base_n

    @property
    def n_split_neurons(self) -> int:
        return len(self._by_parent)

    def compartments_of(self, body_id: int) -> dict[str, int]:
        """Return `{comp_name: node_idx}` for a split neuron by MaleCNS `bodyId`."""
        return dict(self._by_body.get(int(body_id), {}))

    def compartments_of_idx(self, parent_idx: int) -> dict[str, int]:
        """Return `{comp_name: node_idx}` for a split neuron by its original index `parent_idx`."""
        return dict(self._by_parent.get(int(parent_idx), {}))

    def bind_gaps(self, c_derived: Connectome) -> Connectome:
        """Register this model's axial conductances on a derived connectome of the same size."""
        if c_derived.n != self.connectome.n:
            msg = f"connectome size {c_derived.n} != model size {self.connectome.n}"
            raise ValueError(msg)
        _merge_and_register_gaps(c_derived, self.axial_u, self.axial_v, self.axial_g)
        return c_derived

    def subgraph(
        self, idx: Sequence[int] | np.ndarray, *, include_siblings: bool = True
    ) -> tuple[Connectome, np.ndarray]:
        """Induced subgraph with axial coupling preserved; returns `(c_sub, kept_mc_indices)`."""
        sel = set(np.asarray(idx, dtype=np.int64).tolist())
        if include_siblings:
            extra: list[int] = []
            for i in list(sel):
                p = int(self.parent_of[i])
                if p in self._by_parent:
                    extra.extend(self._by_parent[p].values())
            sel.update(extra)
        kept = np.array(sorted(sel), dtype=np.int32)
        c_sub = self.connectome.subgraph(kept)
        remap = np.full(self.connectome.n, -1, dtype=np.int32)
        remap[kept] = np.arange(kept.size, dtype=np.int32)
        u = remap[self.axial_u]
        v = remap[self.axial_v]
        valid = (u >= 0) & (v >= 0)
        _merge_and_register_gaps(c_sub, u[valid], v[valid], self.axial_g[valid])
        return c_sub, kept

    def effective_r_in(self) -> np.ndarray:
        """Exact coupled cable Thevenin input resistance (GOhm) per node of `self.connectome`."""
        r_loc = lif.resistance(self.connectome).astype(np.float64, copy=True)
        r_eff = r_loc.copy()
        # Group axial edges by parent neuron tree so each solve is tiny (2x2 to 5x5).
        tree_edges: dict[int, list[tuple[int, int, float]]] = {}
        for u, v, g in zip(
            self.axial_u.tolist(), self.axial_v.tolist(), self.axial_g.tolist(), strict=True
        ):
            tree_edges.setdefault(int(self.parent_of[u]), []).append((u, v, g))
        for p_idx, edges in tree_edges.items():
            nodes = sorted(self._by_parent[p_idx].values())
            loc = {nid: k for k, nid in enumerate(nodes)}
            mat = np.diag([1.0 / max(r_loc[nid], 1e-9) for nid in nodes])
            for u, v, g in edges:
                a, b = loc[u], loc[v]
                mat[a, a] += g
                mat[b, b] += g
                mat[a, b] -= g
                mat[b, a] -= g
            inv = np.linalg.inv(mat)
            for idx_local, nid in enumerate(nodes):
                r_eff[nid] = float(inv[idx_local, idx_local])
        return r_eff


def _load_tables(
    types: Sequence[str] | None, families: Sequence[str] | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = malecns_dir()
    edges_path = base / "compartments.parquet"
    nodes_path = base / "compartment_nodes.parquet"
    if not edges_path.exists() or not nodes_path.exists():
        msg = (
            f"Missing compartment tables in {base}; run "
            "`python -m learn2fly.build.build_compartments` first."
        )
        raise FileNotFoundError(msg)
    nodes = pd.read_parquet(nodes_path)
    if types is not None or families is not None:
        mask = np.zeros(len(nodes), dtype=bool)
        if types is not None:
            tset = set(types)
            mask |= nodes["type"].isin(tset).to_numpy() | nodes["family"].isin(tset).to_numpy()
        if families is not None:
            mask |= nodes["family"].isin(set(families)).to_numpy()
        nodes = nodes.loc[mask].copy()
    # Keep only neurons with >= 2 compartments.
    counts = nodes.groupby("bodyId")["comp"].transform("size")
    nodes = nodes.loc[counts >= 2].reset_index(drop=True)
    edges = pd.read_parquet(edges_path)
    if len(nodes):
        edges = edges.loc[edges["body_post"].isin(nodes["bodyId"].unique())].reset_index(drop=True)
    else:
        edges = edges.iloc[:0].copy()
    return edges, nodes


def expand_compartments(
    c: Connectome,
    p: lif.Params | None = None,
    *,
    types: Sequence[str] | None = None,
    families: Sequence[str] | None = None,
    g0: float = AXIAL_G0_NS,
    lambda_um: float = AXIAL_LAMBDA_UM,
    passive_secondary: bool = True,
) -> MultiCompartmentModel:
    """Expand multi-arbor neurons in `c` into 3D EM compartments coupled via `lif.gap`."""
    p_ref = lif.Params(lif.NETWORK_GAIN) if p is None else p
    edges_df, nodes_df = _load_tables(types, families)
    bid_to_idx = pd.Series(np.arange(c.n, dtype=np.int32), index=c.neurons["bodyId"].to_numpy())
    nodes_df = nodes_df.loc[nodes_df["bodyId"].isin(bid_to_idx.index)].copy()
    nodes_df["parent_idx"] = bid_to_idx.loc[nodes_df["bodyId"].to_numpy()].to_numpy(np.int32)
    nodes_df = nodes_df.sort_values(["parent_idx", "comp_idx"]).reset_index(drop=True)

    prim = nodes_df["is_primary"].to_numpy(bool)
    n_sec = int((~prim).sum())
    n_mc = c.n + n_sec

    node_idx = np.empty(len(nodes_df), dtype=np.int32)
    node_idx[prim] = nodes_df.loc[prim, "parent_idx"].to_numpy(np.int32)
    node_idx[~prim] = np.arange(c.n, n_mc, dtype=np.int32)
    nodes_df["node_idx"] = node_idx

    # Parent resting potentials (recorded in-vivo rest for FAMILIES, else p_ref.v_rest) so
    # secondary arbors sit at the exact same resting voltage as their parent SIZ (zero rest drift).
    rest_table = {k: row[0] for k, row in lif.FAMILIES.items() if row[0] is not None}
    parent_rest = lif.by_family(c, rest_table, p_ref.v_rest)

    # Build expanded neurons table while preserving indices 0..c.n-1 for existing selectors.
    base_nrn = c.neurons.copy()
    comp_col = np.full(n_mc, "", dtype=object)
    mc_parent = np.arange(n_mc, dtype=np.int32)
    mc_role = np.full(n_mc, "", dtype=object)
    v_th_off = (
        base_nrn["v_th_offset"].to_numpy(float, copy=True)
        if "v_th_offset" in base_nrn
        else np.full(c.n, np.nan, dtype=np.float64)
    )
    held_mv = (
        base_nrn["held_mv"].to_numpy(float, copy=True)
        if "held_mv" in base_nrn
        else np.full(c.n, np.nan, dtype=np.float64)
    )

    sec_df = nodes_df.loc[~prim]
    sec_parents = sec_df["parent_idx"].to_numpy(np.int32)
    sec_rows = base_nrn.iloc[sec_parents].copy().reset_index(drop=True)
    sec_comps = sec_df["comp"].to_numpy(object)
    sec_rows["bodyId"] = -np.arange(1, n_sec + 1, dtype=np.int64)
    sec_rows["type"] = [
        f"{t}@{comp}"
        for t, comp in zip(sec_rows["type"].fillna("").astype(str), sec_comps, strict=True)
    ]
    if "instance" in sec_rows.columns:
        sec_rows["instance"] = [
            f"{inst}@{comp}"
            for inst, comp in zip(
                sec_rows["instance"].fillna("").astype(str), sec_comps, strict=True
            )
        ]
    # Keep class="Kenyon_Cell" on KC secondary lobes so KC->KC muscarinic / zero-nicotinic ROUTES
    # and GABA-B / E_I_FAMILY rules stay active; tag other classes so class selectors keep original size.
    if "class" in sec_rows.columns:
        orig_cls = sec_rows["class"].fillna("").astype(str)
        sec_rows["class"] = [
            cls if cls == "Kenyon_Cell" else (f"{cls}@comp" if cls else "compartment")
            for cls in orig_cls
        ]
    if "superclass" in sec_rows.columns:
        sec_rows["superclass"] = "compartment"

    prim_df = nodes_df.loc[prim]
    comp_col[prim_df["node_idx"].to_numpy(np.int32)] = prim_df["comp"].to_numpy(object)
    mc_role[prim_df["node_idx"].to_numpy(np.int32)] = "primary"
    comp_col[c.n :] = sec_comps
    mc_parent[c.n :] = sec_parents
    mc_role[c.n :] = "secondary"

    sec_v_th = np.full(n_sec, PASSIVE_VTH_OFFSET_MV if passive_secondary else np.nan, np.float64)
    sec_held = parent_rest[sec_parents].astype(np.float64)

    neurons_mc = pd.concat([base_nrn, sec_rows], ignore_index=True)
    neurons_mc["compartment"] = comp_col
    neurons_mc["mc_parent"] = mc_parent
    neurons_mc["mc_role"] = mc_role
    neurons_mc["v_th_offset"] = np.concatenate([v_th_off, sec_v_th])
    neurons_mc["held_mv"] = np.concatenate([held_mv, sec_held])

    # Build lookup maps for parents and compartments.
    by_body: dict[int, dict[str, int]] = {}
    by_parent: dict[int, dict[str, int]] = {}
    for row in nodes_df.itertuples(index=False):
        by_body.setdefault(int(row.bodyId), {})[str(row.comp)] = int(row.node_idx)
        by_parent.setdefault(int(row.parent_idx), {})[str(row.comp)] = int(row.node_idx)

    # Re-route postsynaptic chemical synapses onto each split neuron's real EM arbor compartments.
    is_split_post = np.zeros(c.n, dtype=bool)
    is_split_post[prim_df["parent_idx"].to_numpy(np.int32)] = True
    old_pre = c.pre
    old_post = c.post
    old_w = c.weight
    untouched = ~is_split_post[old_post]

    # Match split edges in `c` against `compartments.parquet` (exact EM counts, weight-conserving).
    split_mask = ~untouched
    s_pre = old_pre[split_mask]
    s_post = old_post[split_mask]
    s_w = old_w[split_mask]
    old_ws = getattr(c, "w_slow", None)
    s_ws = old_ws[split_mask] if old_ws is not None else None

    if s_pre.size and len(edges_df):
        e_pre = bid_to_idx.reindex(edges_df["body_pre"].to_numpy()).to_numpy()
        e_post = bid_to_idx.reindex(edges_df["body_post"].to_numpy()).to_numpy()
        valid_e = np.isfinite(e_pre) & np.isfinite(e_post)
        e_pre = e_pre[valid_e].astype(np.int32)
        e_post = e_post[valid_e].astype(np.int32)
        e_comp = edges_df.loc[valid_e, "post_comp"].to_numpy(object)
        e_n = edges_df.loc[valid_e, "n"].to_numpy(np.float64)
        e_dst = np.array(
            [by_parent[int(p_)][str(cp)] for p_, cp in zip(e_post, e_comp, strict=True)],
            dtype=np.int32,
        )
        # Key each original (pre, post) pair to pull its exact weight `s_w` from `c`.
        stride = np.int64(c.n)
        c_keys = s_pre.astype(np.int64) * stride + s_post.astype(np.int64)
        c_order = np.argsort(c_keys)
        c_keys_s = c_keys[c_order]
        s_w_s = s_w[c_order]
        s_ws_s = s_ws[c_order] if s_ws is not None else None

        e_keys = e_pre.astype(np.int64) * stride + e_post.astype(np.int64)
        pos = np.searchsorted(c_keys_s, e_keys)
        hit = (pos < c_keys_s.size) & (c_keys_s[np.minimum(pos, c_keys_s.size - 1)] == e_keys)
        e_pre, e_dst, e_n, e_keys, pos = e_pre[hit], e_dst[hit], e_n[hit], e_keys[hit], pos[hit]

        # Normalize per (pre, post) key so total weight matches `c.weight` even on scaled graphs.
        tot_per_c = np.bincount(pos, weights=e_n, minlength=c_keys_s.size)
        frac = e_n / np.maximum(tot_per_c[pos], 1.0)
        e_w = (s_w_s[pos] * frac).astype(np.float32)
        e_ws = (s_ws_s[pos] * frac).astype(np.float32) if s_ws_s is not None else None

        # Any edge in `c` absent from parquet falls back safely to Compartment 0 (`s_post`).
        missed = tot_per_c == 0
        if missed.any():
            m_idx = c_order[missed]
            new_pre = np.concatenate([old_pre[untouched], e_pre, s_pre[m_idx]])
            new_post = np.concatenate([old_post[untouched], e_dst, s_post[m_idx]])
            new_w = np.concatenate([old_w[untouched], e_w, s_w[m_idx]])
            new_ws = (
                np.concatenate([old_ws[untouched], e_ws, s_ws[m_idx]])
                if (old_ws is not None and e_ws is not None and s_ws is not None)
                else None
            )
        else:
            new_pre = np.concatenate([old_pre[untouched], e_pre])
            new_post = np.concatenate([old_post[untouched], e_dst])
            new_w = np.concatenate([old_w[untouched], e_w])
            new_ws = (
                np.concatenate([old_ws[untouched], e_ws])
                if (old_ws is not None and e_ws is not None)
                else None
            )
    else:
        new_pre, new_post, new_w, new_ws = old_pre, old_post, old_w, old_ws

    order = np.lexsort((new_post, new_pre))
    new_pre = new_pre[order]
    new_post = new_post[order].astype(np.int32)
    new_w = new_w[order].astype(np.float32)
    new_ws = new_ws[order].astype(np.float32) if new_ws is not None else None
    ptr = np.concatenate(([0], np.cumsum(np.bincount(new_pre, minlength=n_mc)))).astype(np.int64)

    # Preserve exact `in_synapses` on untouched cells (so scaled weights on TabledConnectomes never
    # corrupt `R_in` or `v_rest`), and split each multi-arbor neuron's `in_synapses` by its real EM
    # compartment contact fraction.
    in_syn_mc = np.zeros(n_mc, dtype=np.float64)
    in_syn_mc[: c.n] = c.in_synapses.astype(np.float64)
    if len(nodes_df):
        p_idx_n = nodes_df["parent_idx"].to_numpy(np.int32)
        n_idx_n = nodes_df["node_idx"].to_numpy(np.int32)
        n_syn_n = nodes_df["n_syn"].to_numpy(np.float64)
        tot_p = np.bincount(p_idx_n, weights=n_syn_n, minlength=c.n)
        share = n_syn_n / np.maximum(tot_p[p_idx_n], 1.0)
        in_syn_mc[n_idx_n] = c.in_synapses[p_idx_n].astype(np.float64) * share
    in_syn_mc = in_syn_mc.astype(c.in_synapses.dtype)
    mod_mc = np.concatenate([c.modulatory, np.zeros(n_sec, dtype=bool)])

    base_c_mc = connectome.Connectome(ptr, new_post, new_w, neurons_mc, in_syn_mc, mod_mc)

    # Preserve `rule_names`/`rule_values` (e.g. `load_brain()`, `apply_transcriptomics()`) and
    # `w_slow` when expanding a derived `TabledConnectome`, updating `r` on split compartments.
    has_rules = hasattr(c, "rule_names") and getattr(c, "rule_values", None) is not None
    if has_rules or new_ws is not None:
        extra_fields: list[tuple] = []
        extra_kw: dict[str, object] = {}
        if has_rules:
            rn = tuple(c.rule_names)
            rv_old = np.asarray(c.rule_values)
            rv_mc = np.empty((n_mc, rv_old.shape[1]), dtype=rv_old.dtype)
            rv_mc[: c.n] = rv_old
            rv_mc[c.n :] = rv_old[sec_parents]
            if "r" in rn and len(nodes_df):
                ri = rn.index("r")
                r_new = lif.resistance(base_c_mc)
                split_nodes = nodes_df["node_idx"].to_numpy(np.int32)
                rv_mc[split_nodes, ri] = r_new[split_nodes].astype(rv_mc.dtype)
            if passive_secondary and "v_th" in rn and "v_rest" in rn and n_sec:
                ti = rn.index("v_th")
                vi = rn.index("v_rest")
                rv_mc[c.n :, ti] = rv_mc[c.n :, vi] + PASSIVE_VTH_OFFSET_MV
            extra_fields.extend([
                ("rule_names", tuple, field(default=())),
                ("rule_values", np.ndarray, field(default=None, repr=False)),
                ("rule_memo", dict, field(default_factory=dict, repr=False, compare=False)),
            ])
            extra_kw["rule_names"] = rn
            extra_kw["rule_values"] = rv_mc
        if new_ws is not None:
            extra_fields.append(("w_slow", np.ndarray, field(default=None, repr=False)))
            extra_kw["w_slow"] = new_ws
        mc_cls = dataclasses.make_dataclass(
            "MCConnectome", extra_fields, bases=(connectome.Connectome,), frozen=True
        )
        c_mc = mc_cls(ptr, new_post, new_w, neurons_mc, in_syn_mc, mod_mc, **extra_kw)
    else:
        c_mc = base_c_mc

    # Build bidirectional ohmic axial conductance edges from the real 3D MST cable tree.
    ax_u_list: list[int] = []
    ax_v_list: list[int] = []
    ax_d_list: list[float] = []
    g_per_row = np.zeros(len(nodes_df), dtype=np.float32)
    for row_i, row in enumerate(nodes_df.itertuples(index=False)):
        if row.is_primary or not row.parent_comp:
            continue
        u = by_parent[int(row.parent_idx)][str(row.parent_comp)]
        v = int(row.node_idx)
        d_um = float(row.d_parent_um)
        g_ns = float(axial_conductance(d_um, g0=g0, lambda_um=lambda_um))
        ax_u_list.append(u)
        ax_v_list.append(v)
        ax_d_list.append(d_um)
        g_per_row[row_i] = np.float32(g_ns)

    axial_u = np.asarray(ax_u_list, dtype=np.int32)
    axial_v = np.asarray(ax_v_list, dtype=np.int32)
    axial_d = np.asarray(ax_d_list, dtype=np.float32)
    axial_g = axial_conductance(axial_d, g0=g0, lambda_um=lambda_um).astype(np.float32)

    nodes_df["g_axial_ns"] = g_per_row
    r_loc_all = lif.resistance(c_mc)
    nodes_df["r_local_gohm"] = r_loc_all[nodes_df["node_idx"].to_numpy(np.int32)].astype(np.float32)

    _merge_and_register_gaps(c_mc, axial_u, axial_v, axial_g, source=c)

    return MultiCompartmentModel(
        connectome=c_mc,
        base_n=c.n,
        parent_of=mc_parent,
        comp_name=comp_col,
        axial_u=axial_u,
        axial_v=axial_v,
        axial_g=axial_g,
        axial_d_um=axial_d,
        nodes=nodes_df,
        _by_body=by_body,
        _by_parent=by_parent,
    )


def compartment_summary(mc: MultiCompartmentModel, c_base: Connectome | None = None) -> pd.DataFrame:
    """Per-family compartment audit: synapse counts, 3D distances, axial g, and R_in comparison."""
    r_eff = mc.effective_r_in()
    r_base = None if c_base is None else lif.resistance(c_base)
    nodes = mc.nodes.copy()
    nodes["r_eff_gohm"] = r_eff[nodes["node_idx"].to_numpy(np.int32)]
    if r_base is not None:
        nodes["r_1comp_gohm"] = r_base[nodes["parent_idx"].to_numpy(np.int32)]
    rows = []
    for fam, g in nodes.groupby("family", sort=True):
        prim = g[g["is_primary"]]
        sec = g[~g["is_primary"]]
        rows.append({
            "family": fam,
            "cells": int(g["bodyId"].nunique()),
            "compartments": len(g),
            "synapses": int(g["n_syn"].sum()),
            "primary_comp": str(prim["comp"].mode().iloc[0]) if len(prim) else "",
            "prim_syn_med": float(prim["n_syn"].median()) if len(prim) else 0.0,
            "d_parent_med_um": float(sec["d_parent_um"].median()) if len(sec) else 0.0,
            "g_axial_med_ns": float(sec["g_axial_ns"].median()) if len(sec) else 0.0,
            "r_1comp_gohm": float(prim["r_1comp_gohm"].median()) if r_base is not None else np.nan,
            "r_local_gohm": float(prim["r_local_gohm"].median()) if len(prim) else np.nan,
            "r_eff_gohm": float(prim["r_eff_gohm"].median()) if len(prim) else np.nan,
        })
    return pd.DataFrame(rows)


def _clear_cuda() -> None:
    gc.collect()
    if gpu.available():
        gpu.torch.cuda.empty_cache()


def _verify_em_audit(c: Connectome, mc: MultiCompartmentModel) -> None:
    """1. EM compartment audit across DNa02, EPG, PEN1, ALPN, KCg-m, MN9."""
    print("\n=== 1. EM Compartment & Cable Physics Audit ===")
    syn_base = float(c.in_synapses.sum())
    syn_mc = float(mc.connectome.in_synapses.sum())
    print(
        f"Graph expansion: {c.n:,} -> {mc.connectome.n:,} nodes (+{mc.n_added:,} compartments "
        f"across {mc.n_split_neurons:,} neurons, {mc.axial_u.size:,} axial links)"
    )
    print(f"Synapse conservation: 1-comp={syn_base:,.0f}, multi-comp={syn_mc:,.0f} (diff={syn_mc - syn_base:.1f})")

    summary = compartment_summary(mc, c)
    focus = ["DNa02", "EPG", "PEN_a(PEN1)", "ALPN", "KCg-m", "MN9"]
    sub = summary[summary["family"].isin(focus)].set_index("family").loc[focus].reset_index()
    print(sub.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    r_eff = mc.effective_r_in()
    r_base = lif.resistance(c)
    for fam in focus:
        fg = mc.nodes[mc.nodes["family"] == fam]
        bid = int(fg["bodyId"].iloc[0])
        cg = fg[fg["bodyId"] == bid].sort_values("comp_idx")
        p_idx = int(cg["parent_idx"].iloc[0])
        parts = [
            f"{r.comp}(n={int(r.n_syn)}, d={r.d_parent_um:.1f}um, g={r.g_axial_ns:.2f}nS, "
            f"Rloc={r.r_local_gohm:.3f}, Reff={r_eff[int(r.node_idx)]:.3f} GOhm)"
            for r in cg.itertuples(index=False)
        ]
        print(f"  {fam:12s} [{bid}] R_1comp={r_base[p_idx]:.3f} GOhm -> " + " | ".join(parts))

    # ALPN AL vs LH/CA and KCg-m CA vs PED/gL synapse fractions
    for fam, prim_name in (("ALPN", "AL"), ("KCg-m", "CA")):
        fg = mc.nodes[mc.nodes["family"] == fam]
        by_c = fg.groupby("comp")["n_syn"].sum()
        tot = int(by_c.sum())
        fracs = ", ".join(f"{k}={int(v):,}({100.0 * v / tot:.1f}%)" for k, v in by_c.items())
        print(f"  {fam} EM split ({prim_name} primary): {fracs}")


def _verify_dna02_deshunting(c: Connectome, mc: MultiCompartmentModel, p: lif.Params) -> None:
    """2. DNa02 natural somatic de-shunting under uncalibrated 1x PFL3 steering drive on CUDA."""
    print("\n=== 2. DNa02 Natural De-Shunting (1x Uncalibrated Raw Weights, CUDA) ===")
    pfl3 = c.select(["PFL3"])
    dna02 = c.select(["DNa02"])
    # Pick right-side DNa02 (10360) and the PFL3 neurons synapsing onto it (100% raw 1x weights).
    sides = c.neurons["somaSide"].fillna("").to_numpy()
    d2_r = int(dna02[sides[dna02] == "R"][0])
    d2_comps = mc.compartments_of_idx(d2_r)
    pfl3_to_d2r = np.array([i for i in pfl3 if c.synapses(np.array([i]), np.array([d2_r])) > 0], np.int32)
    syn_total = c.synapses(pfl3_to_d2r, np.array([d2_r]))
    syn_lal = mc.connectome.synapses(pfl3_to_d2r, np.array([d2_comps["LAL"]]))

    # Benign physiological steering compass activity (subthreshold 40 Hz + driving 100 Hz on PFL3 -> DNa02_R).
    stim_sub = [lif.Stimulus(pfl3_to_d2r, 40.0, 50.0, 250.0)]
    stim_drv = [lif.Stimulus(pfl3_to_d2r, 100.0, 50.0, 250.0)]
    dur_ms = 300.0
    comp_names = [n for n in ("LAL", "VES", "IPS_SPS", "GNG_BRAIN", "VNC") if n in d2_comps]
    probes_mc = [d2_comps[k] for k in comp_names]

    s1_sub, s1_drv = gpu.run_many(
        c,
        [
            lif.Job(c, p, dur_ms, stim_sub, seed=0, probe=[d2_r]),
            lif.Job(c, p, dur_ms, stim_drv, seed=0, probe=[d2_r]),
        ],
        precision="f32",
    )
    _clear_cuda()
    s_mc_sub, s_mc_drv = gpu.run_many(
        mc.connectome,
        [
            lif.Job(mc.connectome, p, dur_ms, stim_sub, seed=0, probe=probes_mc),
            lif.Job(mc.connectome, p, dur_ms, stim_drv, seed=0, probe=probes_mc),
        ],
        precision="f32",
    )
    _clear_cuda()

    sl = slice(round(80.0 / p.dt), round(250.0 / p.dt))
    v_rest = p.v_rest
    dv1_sub = float(np.nanmean(s1_sub.v[0, sl]) - v_rest)
    dvm_sub = float(np.nanmean(s_mc_sub.v[0, sl]) - v_rest)
    dv1_drv = float(np.nanmean(s1_drv.v[0, sl]) - v_rest)
    rate_1 = s1_drv.rate(np.array([d2_r]), 50.0, 250.0)
    dvm_drv = float(np.nanmean(s_mc_drv.v[0, sl]) - v_rest)
    rate_mc = s_mc_drv.rate(np.array([d2_r]), 50.0, 250.0)
    dv_by_comp = {
        name: float(np.nanmean(s_mc_sub.v[k, sl]) - v_rest)
        for k, name in enumerate(comp_names)
    }

    r_1 = float(lif.resistance(c)[d2_r])
    r_loc = float(lif.resistance(mc.connectome)[d2_r])
    r_eff = float(mc.effective_r_in()[d2_r])
    print(
        f"PFL3 -> DNa02_R ({pfl3_to_d2r.size} cells, {syn_total} syn total, "
        f"{syn_lal} [{100.0 * syn_lal / max(syn_total, 1):.1f}%] in LAL) at 1x raw weights:"
    )
    print(
        f"  1-comp DNa02     : R={r_1:.3f} GOhm | 40Hz subth dV={dv1_sub:+6.2f} mV | "
        f"100Hz dV={dv1_drv:+6.2f} mV, rate={rate_1:5.1f} Hz"
    )
    print(
        f"  Multi-comp @LAL  : Rloc={r_loc:.3f}, Reff={r_eff:.3f} GOhm ({r_eff / r_1:.2f}x) | "
        f"40Hz subth dV={dvm_sub:+6.2f} mV ({dvm_sub / max(dv1_sub, 1e-6):.2f}x) | "
        f"100Hz dV={dvm_drv:+6.2f} mV, rate={rate_mc:5.1f} Hz"
    )
    cable_str = ", ".join(f"{k}={v:+.2f} mV" for k, v in dv_by_comp.items())
    print(f"  40Hz cable grad. : {cable_str}")


def _verify_pen1_separation(c: Connectome, mc: MultiCompartmentModel, p: lif.Params) -> None:
    """3. Natural PEN_a(PEN1) PB-dendrite vs EB-axon separation without manual EB zeroing."""
    print("\n=== 3. Natural PEN_a(PEN1) PB-Dendrite vs EB-Axon Separation (CUDA) ===")
    epg = c.select(["EPG"])
    pen1 = c.select(["PEN_a(PEN1)"])
    pb_nodes = np.array([mc.compartments_of_idx(int(i))["PB"] for i in pen1], dtype=np.int32)
    no_nodes = np.array([mc.compartments_of_idx(int(i))["NO"] for i in pen1], dtype=np.int32)
    eb_nodes = np.array([mc.compartments_of_idx(int(i))["EB"] for i in pen1], dtype=np.int32)

    syn_pb = mc.connectome.synapses(epg, pb_nodes)
    syn_no = mc.connectome.synapses(epg, no_nodes)
    syn_eb = mc.connectome.synapses(epg, eb_nodes)
    syn_tot = syn_pb + syn_no + syn_eb
    print(
        f"EPG -> PEN_a(PEN1) EM synapses ({syn_tot:,} total): "
        f"PB={syn_pb:,} ({100.0 * syn_pb / syn_tot:.1f}%), "
        f"NO={syn_no:,} ({100.0 * syn_no / syn_tot:.1f}%), "
        f"EB={syn_eb:,} ({100.0 * syn_eb / syn_tot:.1f}%)"
    )

    # Probe one PEN1 cell receiving strong EPG->EB and EPG->PB contacts under benign compass drive
    # plus a matched subthreshold conductance probe injected at PB vs EB.
    pick = 0
    for k in range(pen1.size):
        if mc.connectome.synapses(epg, np.array([pb_nodes[k]])) >= 20 and mc.connectome.synapses(
            epg, np.array([eb_nodes[k]])
        ) >= 100:
            pick = k
            break
    pb_i, no_i, eb_i = int(pb_nodes[pick]), int(no_nodes[pick]), int(eb_nodes[pick])
    probes = [pb_i, no_i, eb_i]

    # (a) Gentle EPG compass drive (30 Hz) onto the full brain at 1x raw weights
    epg_pre_eb = np.array(
        [i for i in epg if mc.connectome.synapses(np.array([i]), np.array([eb_i])) > 0
         and mc.connectome.synapses(np.array([i]), np.array([pb_i])) == 0],
        dtype=np.int32,
    )
    epg_pre_pb = np.array(
        [i for i in epg if mc.connectome.synapses(np.array([i]), np.array([pb_i])) > 0],
        dtype=np.int32,
    )
    dur_ms = 250.0
    sl = slice(round(80.0 / p.dt), round(200.0 / p.dt))
    jobs = [
        lif.Job(mc.connectome, p, dur_ms, [lif.Stimulus(epg_pre_eb, 40.0, 50.0, 200.0)], 0, probes),
        lif.Job(mc.connectome, p, dur_ms, [lif.Stimulus(epg_pre_pb, 40.0, 50.0, 200.0)], 0, probes),
        lif.Job(
            mc.connectome, p, dur_ms,
            [lif.Stimulus(np.array([eb_i], np.int32), 0.0, 50.0, 200.0, conductance_ns=0.25)],
            0, probes,
        ),
        lif.Job(
            mc.connectome, p, dur_ms,
            [lif.Stimulus(np.array([pb_i], np.int32), 0.0, 50.0, 200.0, conductance_ns=0.25)],
            0, probes,
        ),
    ]
    res = gpu.run_many(mc.connectome, jobs, precision="f32")
    _clear_cuda()

    labels = [
        f"EPG(EB-only, {epg_pre_eb.size} cells) -> PEN1",
        f"EPG(PB-targeting, {epg_pre_pb.size} cells) -> PEN1",
        "0.25 nS conductance into PEN1@EB (axonal)",
        "0.25 nS conductance into PEN1@PB (dendritic)",
    ]
    for lbl, spk in zip(labels, res, strict=True):
        dv_pb = float(np.nanmean(spk.v[0, sl]) - p.v_rest)
        dv_no = float(np.nanmean(spk.v[1, sl]) - p.v_rest)
        dv_eb = float(np.nanmean(spk.v[2, sl]) - p.v_rest)
        ratio = dv_pb / dv_eb if abs(dv_eb) > 1e-6 else np.nan
        print(f"  {lbl:44s}: dV_PB={dv_pb:+6.2f} mV, dV_NO={dv_no:+6.2f} mV, dV_EB={dv_eb:+6.2f} mV (PB/EB={ratio:.2f})")


def _verify_cuda_stability_and_parity(c: Connectome, mc: MultiCompartmentModel, p: lif.Params) -> None:
    """4. Whole-brain CUDA resting stability + CPU vs GPU bit-exact f64 subcircuit parity."""
    print("\n=== 4. Whole-Brain CUDA Stability & CPU/GPU Bit-Exact f64 Parity ===")
    t0 = time.perf_counter()
    sess = session.Session(mc.connectome, p, seeds=[0])
    spk_mc = sess.run(300.0)[0]
    dt_s = time.perf_counter() - t0
    rate_mc = spk_mc.rate(np.arange(mc.connectome.n, dtype=np.int32), 0.0, 300.0)
    rate_orig = spk_mc.rate(np.arange(c.n, dtype=np.int32), 0.0, 300.0)
    sec_spikes = spk_mc.count(np.arange(c.n, mc.connectome.n, dtype=np.int32), 0.0, 300.0)
    print(
        f"Whole-brain Session(c_mc, 300 ms, CUDA): censored={spk_mc.censored}, "
        f"rate_all={rate_mc:.3f} Hz, rate_orig={rate_orig:.3f} Hz, "
        f"passive_sec_spikes={sec_spikes} ({dt_s:.2f}s)"
    )
    del sess, spk_mc
    _clear_cuda()

    # Subcircuit CPU vs GPU bit-exact f64 parity check with multi-compartment axial coupling.
    core_idx = np.unique(np.concatenate([
        c.select(["DNa02", "PFL3", "EPG", "PEN_a(PEN1)", "MN9"]),
    ]))
    c_sub, kept = mc.subgraph(core_idx, include_siblings=True)
    pos_map = {int(orig): int(i) for i, orig in enumerate(kept)}
    pfl3_sub = np.array([pos_map[int(i)] for i in c.select(["PFL3"])], dtype=np.int32)
    d2_r = int(c.select(["DNa02"])[0])
    pen1_0 = int(c.select(["PEN_a(PEN1)"])[0])
    probes_orig = [
        *mc.compartments_of_idx(d2_r).values(),
        *mc.compartments_of_idx(pen1_0).values(),
    ]
    probes_sub = [pos_map[i] for i in probes_orig]
    stim_sub = [lif.Stimulus(pfl3_sub, 80.0, 20.0, 120.0)]

    spk_cpu = lif.run(c_sub, p, 150.0, stimuli=stim_sub, seed=7, probe=probes_sub)
    spk_gpu = gpu.run_many(
        c_sub, [lif.Job(c_sub, p, 150.0, stim_sub, seed=7, probe=probes_sub)], precision="f64"
    )[0]
    _clear_cuda()

    same_count = spk_cpu.t_ms.size == spk_gpu.t_ms.size
    same_spikes = (
        same_count
        and bool(np.array_equal(spk_cpu.neuron, spk_gpu.neuron))
        and bool(np.allclose(spk_cpu.t_ms, spk_gpu.t_ms, atol=1e-12, rtol=0.0))
    )
    max_dv = float(np.nanmax(np.abs(spk_cpu.v - spk_gpu.v)))
    print(
        f"Subcircuit CPU vs GPU f64 parity ({c_sub.n} nodes, {len(probes_sub)} probed compartments): "
        f"spikes={spk_cpu.t_ms.size}/{spk_gpu.t_ms.size}, exact_match={same_spikes}, "
        f"max|V_cpu - V_gpu|={max_dv:.3e} mV"
    )
    if not same_spikes or max_dv > 1e-11:
        msg = f"CPU/GPU f64 parity failed: exact_match={same_spikes}, max_dv={max_dv}"
        raise RuntimeError(msg)


def main() -> None:
    t0 = time.perf_counter()
    c = connectome.load()
    p = lif.Params(lif.NETWORK_GAIN)
    mc = expand_compartments(c, p)
    print(f"Loaded and expanded connectome in {time.perf_counter() - t0:.2f}s (CUDA={gpu.available()})")
    _verify_em_audit(c, mc)
    _verify_dna02_deshunting(c, mc, p)
    _verify_pen1_separation(c, mc, p)
    _verify_cuda_stability_and_parity(c, mc, p)


if __name__ == "__main__":
    main()
