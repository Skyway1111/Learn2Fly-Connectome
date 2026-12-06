"""Stream MaleCNS 3D EM synapses to build canonical multi-compartment arbor tables.

Reads `syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather` and body annotations to emit:
- `data/malecns-v1.0/compartments.parquet`: exact EM counts `(body_pre, body_post, pre_comp, post_comp, n)`.
- `data/malecns-v1.0/compartment_nodes.parquet`: per-(neuron, compartment) 3D centroids (um),
  distance to primary-neurite root (`tosomaLocation` / `somaLocation`), and 3D MST cable lengths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as pf
from pyarrow import ipc

from learn2fly import DATA
from learn2fly.core import connectome

VOXEL_UM = 0.008  # MaleCNS 8 nm isotropic voxels
MIN_COMP_SYN = 10  # merge minor ROI clusters below this count into nearest canonical arbor

_FALLBACK_MALECNS = Path("/home/Matthew/claude-code/Learn2Fly-Connectome/data/malecns-v1.0")

# Exact target cell types plus prefix (`PFNm_`, `PFNp_`) and class (`ALPN`) families.
TARGET_TYPES = frozenset({
    "DNa02", "DNa01", "DNb01", "DNb02", "DNp09", "MDN",
    "EPG", "PEN_a(PEN1)", "PEN_b(PEN2)", "PFL3",
    "KCg-m", "MBON01", "MBON27", "MN9",
})
PFN_PREFIXES = ("PFNm_", "PFNp_")

# Ordered canonical compartments per family; index 0 is the primary / spike-initiation arbor.
FAMILY_COMPS: dict[str, tuple[str, ...]] = {
    "DNa02": ("LAL", "VES", "IPS_SPS", "GNG_BRAIN", "VNC"),
    "DNa01": ("LAL", "VES", "GNG_BRAIN", "IPS_SPS", "VNC"),
    "DNb01": ("LAL", "IPS_SPS", "VES", "GNG_BRAIN", "VNC"),
    "DNb02": ("IPS_SPS", "VES", "GNG_BRAIN", "LAL", "VNC"),
    "DNp09": ("PVLP_AVLP", "ICL", "GNG_BRAIN", "VNC"),
    "MDN": ("LAL", "VES", "GNG_BRAIN", "VNC"),
    "EPG": ("EB", "PB", "LAL"),
    "PEN_a(PEN1)": ("PB", "NO", "EB"),
    "PEN_b(PEN2)": ("PB", "NO", "EB"),
    "PFL3": ("FB", "PB", "LAL"),
    "PFN": ("PB", "NO", "FB"),
    "KCg-m": ("CA", "PED", "gL"),
    "MBON01": ("MB_LOBE", "CRE", "SMP"),
    "MBON27": ("MB_LOBE", "CRE", "LAL", "SMP"),
    "ALPN": ("AL", "CA", "LH"),
    "MN9": ("SEZ", "DISTAL"),
}

_VNC_PREFIXES = (
    "LegNp", "HTct", "NTct", "WTct", "IntTct", "LTct", "ANm",
    "VNC", "CV-", "Ov", "mVAC", "AMNp", "ADMN", "PDMN", "ProNm", "MesoNm", "MetaNm",
)
_MB_LOBES = frozenset({"gL", "bL", "b'L", "aL", "a'L", "PED"})


def malecns_dir() -> Path:
    """Resolve `malecns-v1.0` data directory via `learn2fly.DATA`, with worktree fallback."""
    primary = Path(DATA) / "malecns-v1.0"
    if (primary / "neurons.parquet").exists():
        return primary
    if (_FALLBACK_MALECNS / "neurons.parquet").exists():
        return _FALLBACK_MALECNS
    return primary


def neuron_family(cell_type: object, cell_class: object) -> str | None:
    """Return canonical multi-compartment family name for a neuron, or None if unsplit."""
    if cell_class == "ALPN":
        return "ALPN"
    if isinstance(cell_type, str):
        if cell_type in TARGET_TYPES:
            return cell_type
        if cell_type.startswith(PFN_PREFIXES):
            return "PFN"
    return None


def _base_roi(raw: str) -> str:
    """Strip hemisphere/segment suffixes and collapse VNC neuropils to `VNC`."""
    if raw.startswith(_VNC_PREFIXES):
        return "VNC"
    return raw.split("(")[0] if "(" in raw else raw


def map_roi(family: str, raw: str) -> str | None:
    """Map a raw `primary_post` neuropil to its canonical compartment, or None for minor ROIs."""
    roi = _base_roi(raw)
    if family in ("DNa02", "DNa01", "DNb01", "DNb02", "MDN"):
        if roi == "LAL":
            return "LAL"
        if roi == "VES":
            return "VES"
        if roi in ("IPS", "SPS"):
            return "IPS_SPS"
        if roi == "VNC":
            return "VNC"
        return "GNG_BRAIN"
    if family == "DNp09":
        if roi in ("PVLP", "AVLP", "PLP", "AOTU"):
            return "PVLP_AVLP"
        if roi == "ICL":
            return "ICL"
        if roi == "VNC":
            return "VNC"
        return "GNG_BRAIN"
    if family == "EPG":
        return roi if roi in ("EB", "PB", "LAL") else None
    if family in ("PEN_a(PEN1)", "PEN_b(PEN2)"):
        return roi if roi in ("PB", "NO", "EB") else None
    if family == "PFL3":
        return roi if roi in ("FB", "PB", "LAL") else None
    if family == "PFN":
        return roi if roi in ("PB", "NO", "FB") else None
    if family == "KCg-m":
        if roi == "CA":
            return "CA"
        if roi == "PED":
            return "PED"
        if roi in _MB_LOBES or roi == "CRE":
            return "gL"
        return None
    if family in ("MBON01", "MBON27"):
        if roi in _MB_LOBES:
            return "MB_LOBE"
        if roi == "CRE":
            return "CRE"
        if family == "MBON27" and roi == "LAL":
            return "LAL"
        if roi in ("SMP", "SIP", "SLP"):
            return "SMP"
        return None
    if family == "ALPN":
        if roi == "AL":
            return "AL"
        if roi == "CA":
            return "CA"
        if roi in ("LH", "PLP", "SLP", "SIP", "SCL", "AVLP", "PVLP"):
            return "LH"
        return None
    if family == "MN9":
        return "SEZ" if roi == "GNG" else "DISTAL"
    return None


def _root_um(ann: pd.DataFrame, bid: int) -> np.ndarray | None:
    """Return 3D primary-neurite root (um) from `tosomaLocation`, fallback `somaLocation`."""
    if bid not in ann.index:
        return None
    row = ann.loc[bid]
    for col in ("tosomaLocation", "somaLocation"):
        loc = row[col]
        if loc is not None and len(loc) == 3:
            return np.asarray(loc, dtype=np.float64) * VOXEL_UM
    return None


def _mst_parents(comps: list[str], coords: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Prim's 3D Euclidean MST rooted at index 0 (`comps[0]`)."""
    k = len(comps)
    parent = [""] * k
    dist = np.zeros(k, dtype=np.float32)
    if k <= 1:
        return parent, dist
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    in_tree = np.zeros(k, dtype=bool)
    in_tree[0] = True
    for _ in range(k - 1):
        best_u, best_v, best_d = -1, -1, np.inf
        for u in np.flatnonzero(in_tree):
            for v in np.flatnonzero(~in_tree):
                if dmat[u, v] < best_d:
                    best_u, best_v, best_d = int(u), int(v), float(dmat[u, v])
        in_tree[best_v] = True
        parent[best_v] = comps[best_u]
        dist[best_v] = np.float32(best_d)
    return parent, dist


def build(out_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream MaleCNS synapses and write `compartments.parquet` & `compartment_nodes.parquet`."""
    base = malecns_dir() if out_dir is None else Path(out_dir)
    syn_path = base / "syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather"
    ann_path = base / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    out_edges = base / "compartments.parquet"
    out_nodes = base / "compartment_nodes.parquet"

    neurons = connectome.load().neurons
    fams = [
        neuron_family(t, cls)
        for t, cls in zip(neurons.type, neurons["class"], strict=True)
    ]
    is_target = np.array([f is not None for f in fams], dtype=bool)
    target_df = neurons.loc[is_target, ["bodyId", "type", "class"]].copy()
    target_df["family"] = [f for f in fams if f is not None]
    bid_to_fam = dict(zip(target_df.bodyId.astype(np.int64), target_df.family, strict=True))
    bid_to_type = dict(
        zip(target_df.bodyId.astype(np.int64), target_df.type.fillna("").astype(str), strict=True)
    )
    target_ids = target_df.bodyId.to_numpy(np.int64)
    target_arr = pa.array(target_ids)
    traced_arr = pa.array(neurons.bodyId.to_numpy(np.int64))

    ann = (
        pf.read_table(ann_path, columns=["bodyId", "somaLocation", "tosomaLocation"])
        .to_pandas()
        .drop_duplicates("bodyId")
        .set_index("bodyId")
    )

    reader = ipc.open_file(syn_path)
    edge_parts: list[pd.DataFrame] = []
    geom_parts: list[pd.DataFrame] = []
    cols = ["body_pre", "body_post", "x_post", "y_post", "z_post", "primary_post"]
    for i in range(reader.num_record_batches):
        b = reader.get_batch(i).select(cols)
        mask = pc.and_(
            pc.is_in(b.column("body_post"), value_set=target_arr),
            pc.is_in(b.column("body_pre"), value_set=traced_arr),
        )
        b = b.filter(mask)
        if not b.num_rows:
            continue
        df = b.to_pandas()
        df["primary_post"] = df["primary_post"].astype(str)
        edge_parts.append(
            df.groupby(["body_pre", "body_post", "primary_post"], sort=False)
            .size()
            .rename("n")
            .reset_index()
        )
        geom_parts.append(
            df.groupby(["body_post", "primary_post"], sort=False)
            .agg(
                n=("x_post", "size"),
                sx=("x_post", "sum"),
                sy=("y_post", "sum"),
                sz=("z_post", "sum"),
            )
            .reset_index()
        )

    raw_edges = (
        pd.concat(edge_parts, ignore_index=True)
        .groupby(["body_pre", "body_post", "primary_post"], sort=False, as_index=False)["n"]
        .sum()
    )
    raw_geom = (
        pd.concat(geom_parts, ignore_index=True)
        .groupby(["body_post", "primary_post"], sort=False, as_index=False)
        .sum()
    )

    # Resolve per-(body_post, primary_post) -> canonical compartment, merging minor ROIs by 3D centroid.
    roi_map: dict[tuple[int, str], str] = {}
    node_rows: list[dict[str, object]] = []
    primary_comp_of: dict[int, str] = {}

    for bid, g in raw_geom.groupby("body_post", sort=False):
        bid_i = int(bid)
        fam = bid_to_fam[bid_i]
        order = FAMILY_COMPS[fam]
        mapped = [map_roi(fam, r) for r in g["primary_post"]]
        g = g.assign(canon=mapped)

        # Accumulate candidate canonical compartments.
        cand = g[g["canon"].notna()].groupby("canon", sort=False).agg(
            n=("n", "sum"), sx=("sx", "sum"), sy=("sy", "sum"), sz=("sz", "sum"),
        )
        keep = [c for c in order if c in cand.index and int(cand.loc[c, "n"]) >= MIN_COMP_SYN]
        if not keep:
            # Fallback: keep the single largest canonical or raw ROI as comp 0.
            if len(cand):
                keep = [str(cand["n"].idxmax())]
            else:
                keep = [order[0]]
        # Ensure primary compartment is first if present; otherwise closest to root (or largest).
        root = _root_um(ann, bid_i)
        if len(cand):
            keep_xyz = {
                c: np.array([cand.loc[c, "sx"], cand.loc[c, "sy"], cand.loc[c, "sz"]], float)
                / float(cand.loc[c, "n"])
                * VOXEL_UM
                for c in keep
                if c in cand.index
            }
        else:
            all_xyz = (
                np.array([g["sx"].sum(), g["sy"].sum(), g["sz"].sum()], float)
                / float(g["n"].sum())
                * VOXEL_UM
            )
            keep_xyz = {keep[0]: all_xyz}

        # Assign every raw ROI of this cell to its kept canonical compartment (nearest 3D centroid for unkept).
        keep_names = list(keep_xyz)
        keep_arr = np.stack([keep_xyz[c] for c in keep_names], axis=0)
        for row in g.itertuples(index=False):
            if row.canon in keep_xyz:
                dst = row.canon
            else:
                pt = np.array([row.sx, row.sy, row.sz], float) / float(row.n) * VOXEL_UM
                dst = keep_names[int(np.argmin(np.linalg.norm(keep_arr - pt, axis=1)))]
            roi_map[(bid_i, row.primary_post)] = dst

        # Recompute final centroids after absorbing minor ROIs so synapse counts are 100% exact.
        g = g.assign(final=[roi_map[(bid_i, r)] for r in g["primary_post"]])
        final = g.groupby("final", sort=False).agg(
            n=("n", "sum"), sx=("sx", "sum"), sy=("sy", "sum"), sz=("sz", "sum"),
        )
        ordered = [c for c in order if c in final.index]
        coords = np.stack([
            np.array([final.loc[c, "sx"], final.loc[c, "sy"], final.loc[c, "sz"]], float)
            / float(final.loc[c, "n"])
            * VOXEL_UM
            for c in ordered
        ])
        if order[0] not in ordered and root is not None:
            # Primary canonical arbor absent on this cell: anchor at compartment closest to soma.
            d_r = np.linalg.norm(coords - root, axis=1)
            p_idx = int(np.argmin(d_r))
            if p_idx != 0:
                ordered[0], ordered[p_idx] = ordered[p_idx], ordered[0]
                coords[[0, p_idx]] = coords[[p_idx, 0]]
        ref_root = coords[0] if root is None else root
        d_root = np.linalg.norm(coords - ref_root, axis=1).astype(np.float32)
        parents, d_parent = _mst_parents(ordered, coords)
        primary_comp_of[bid_i] = ordered[0]

        for k, comp in enumerate(ordered):
            node_rows.append({
                "bodyId": np.int64(bid_i),
                "type": bid_to_type[bid_i],
                "family": fam,
                "comp": comp,
                "comp_idx": np.int16(k),
                "is_primary": k == 0,
                "n_syn": np.int32(final.loc[comp, "n"]),
                "x_um": np.float32(coords[k, 0]),
                "y_um": np.float32(coords[k, 1]),
                "z_um": np.float32(coords[k, 2]),
                "d_root_um": np.float32(d_root[k]),
                "parent_comp": parents[k],
                "d_parent_um": np.float32(d_parent[k]),
            })

    raw_edges["post_comp"] = [
        roi_map[(int(bp), r)]
        for bp, r in zip(raw_edges["body_post"], raw_edges["primary_post"], strict=True)
    ]
    raw_edges["pre_comp"] = [primary_comp_of.get(int(bp), "SIZ") for bp in raw_edges["body_pre"]]
    edges_df = (
        raw_edges.groupby(["body_pre", "body_post", "pre_comp", "post_comp"], sort=False, as_index=False)["n"]
        .sum()
    )
    edges_df["body_pre"] = edges_df["body_pre"].astype(np.int64)
    edges_df["body_post"] = edges_df["body_post"].astype(np.int64)
    edges_df["n"] = edges_df["n"].astype(np.int32)

    nodes_df = pd.DataFrame(node_rows)
    edges_df.to_parquet(out_edges, index=False)
    nodes_df.to_parquet(out_nodes, index=False)

    print(
        f"Built {len(nodes_df):,} compartments across {nodes_df.bodyId.nunique():,} neurons "
        f"({int(edges_df.n.sum()):,} synapses, {len(edges_df):,} split edges) -> {out_edges}"
    )
    for fam, fg in nodes_df.groupby("family", sort=True):
        n_cells = fg.bodyId.nunique()
        comps_per = len(fg) / max(n_cells, 1)
        sec = fg[~fg.is_primary]
        med_d = float(sec.d_parent_um.median()) if len(sec) else 0.0
        comp_names = "/".join(fg.groupby("comp").n_syn.sum().sort_values(ascending=False).index)
        print(
            f"  {fam:12s}: {n_cells:4d} cells, {comps_per:4.2f} comps/cell, "
            f"{int(fg.n_syn.sum()):8,d} syn, med d_parent={med_d:5.1f} um [{comp_names}]"
        )
    return edges_df, nodes_df


def main() -> None:
    build()


if __name__ == "__main__":
    main()
