"""Parse Davie 2018 (57k whole-brain) and Ozel 2021 (adult optic-lobe) scRNA-seq atlases
into a compact gene-by-cell-type expression table (`data/atlases/receptor_channel_atlas.parquet`).

    python -m learn2fly.build.build_transcriptomics
"""

from __future__ import annotations

import tarfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from learn2fly import DATA

ATLAS_DIR = Path(DATA) / "atlases"
DAVIE_TAR = ATLAS_DIR / "GSE107451_57k_DGEM_MEX.tar.gz"
DAVIE_META = ATLAS_DIR / "GSE107451_DGRP-551_w1118_WholeBrain_57k_Metadata.tsv.gz"
OZEL_EXPR = ATLAS_DIR / "GSE142787_Log_normalized_average_expression.xlsx"
OZEL_ANNOT = ATLAS_DIR / "ozel_MOESM4.xlsx"
OUT = ATLAS_DIR / "receptor_channel_atlas.parquet"

_XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

# Four core neurophysiological gene panels (exact FlyBase symbols verified against both atlases)
# plus neurotransmitter / gap-junction markers for cluster verification and NT-class profiles.
PANELS: dict[str, tuple[str, ...]] = {
    "ion_channels": (
        "Sh", "Shal", "Shaw", "Shab", "slo", "SK", "Ih", "para",
        "Ca-alpha1D", "Ca-alpha1T", "cac", "Irk1", "Irk2", "Ork1",
    ),
    "synaptic_receptors": (
        "nAChRalpha1", "nAChRalpha2", "nAChRalpha3", "nAChRalpha4",
        "nAChRalpha5", "nAChRalpha6", "nAChRalpha7",
        "nAChRbeta1", "nAChRbeta2", "nAChRbeta3",
        "mAChR-A", "mAChR-B", "Rdl", "Lcch3",
        "GABA-B-R1", "GABA-B-R2", "GABA-B-R3",
        "GluClalpha", "Nmdar1", "Nmdar2", "GluRIA", "GluRIB", "HisCl1", "ort",
    ),
    "monoamine_gpcrs": (
        "Dop1R1", "Dop1R2", "Dop2R", "DopEcR",
        "Octbeta1R", "Octbeta2R", "Octbeta3R", "Oamb", "Oct-TyrR",
        "5-HT1A", "5-HT1B", "5-HT2A", "5-HT2B", "5-HT7", "Pdfr",
    ),
    "neuropeptides": (
        "sNPF", "sNPF-R", "NPF", "NPFR",
        "Dh44", "Dh44-R1", "Dh44-R2", "Dh31", "Dh31-R",
        "Akh", "AkhR", "Ilp2", "Ilp3", "Ilp5", "InR",
        "AstA", "AstA-R1", "AstA-R2", "AstC", "AstC-R1", "AstC-R2",
        "Tk", "TkR86C", "TkR99D", "Mip", "SPR",
        "Lk", "Lkr", "Crz", "CrzR", "SIFa", "SIFaR",
        "Hug", "PK2-R1", "PK2-R2", "Ms", "MsR1", "MsR2",
        "CCHa1", "CCHa1-R", "CCHa2", "CCHa2-R",
        "ITP", "Proc", "Proc-R", "Pdf", "Pdfr",
        "FMRFa", "FMRFaR", "CNMa", "CNMaR",
        "Dsk", "CCKLR-17D1", "CCKLR-17D3", "Nplp1", "Burs", "rk",
    ),
    "nt_markers": (
        "VAChT", "Gad1", "VGlut", "ple", "Trh", "Tdc2", "Vmat", "shakB",
    ),
}


def _ordered_unique(groups: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for name in groups:
        for gene in PANELS[name]:
            if gene not in seen:
                seen.add(gene)
                out.append(gene)
    return tuple(out)


CORE_GENES: tuple[str, ...] = _ordered_unique(
    ("ion_channels", "synaptic_receptors", "monoamine_gpcrs", "neuropeptides")
)
GENES: tuple[str, ...] = _ordered_unique(tuple(PANELS))

_DAVIE_NON_NEURONAL = frozenset({
    "Astrocyte-like", "Ensheathing_glia", "Cortex_glia", "Perineurial_glia",
    "Subperineurial_glia", "Chiasm_glia", "Plasmatocytes", "Hsp",
})
_NT_AGGREGATES: tuple[tuple[str, str], ...] = (
    ("NT:acetylcholine", "VAChT"),
    ("NT:gaba", "Gad1"),
    ("NT:glutamate", "VGlut"),
    ("NT:dopamine", "ple"),
    ("NT:serotonin", "Trh"),
    ("NT:octopamine", "Tdc2"),
)


def _col_index(cell_ref: str) -> int:
    """Excel column letters in cell reference (e.g. 'AB12') -> 0-based column index."""
    idx = 0
    for ch in cell_ref:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - 64)
        else:
            break
    return idx - 1


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    return [
        "".join(t.text or "" for t in si.iter(f"{_XLSX_NS}t"))
        for si in root.findall(f"{_XLSX_NS}si")
    ]


def _sheet_path(zf: zipfile.ZipFile, name_substr: str) -> str:
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    targets = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
    for sheet in wb.iter(f"{_XLSX_NS}sheet"):
        if name_substr.lower() in sheet.attrib.get("name", "").lower():
            target = targets[sheet.attrib[_REL_ID]].lstrip("/")
            return target if target.startswith("xl/") else f"xl/{target}"
    msg = f"worksheet matching {name_substr!r} not found"
    raise KeyError(msg)


def _cell_text(cell: ET.Element, shared: list[str]) -> str:
    t = cell.attrib.get("t")
    v = cell.find(f"{_XLSX_NS}v")
    if v is None:
        is_el = cell.find(f"{_XLSX_NS}is")
        return "".join(x.text or "" for x in is_el.iter(f"{_XLSX_NS}t")) if is_el is not None else ""
    text = v.text or ""
    return shared[int(text)] if t == "s" else text


def parse_ozel_annotations(path: Path = OZEL_ANNOT) -> dict[str, str]:
    """Read Ozel 2021 MOESM4 cluster_id -> cell-type annotation map."""
    out: dict[str, str] = {}
    with zipfile.ZipFile(path) as zf:
        shared = _read_shared_strings(zf)
        sheet = _sheet_path(zf, "Annotation")
        with zf.open(sheet) as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag != f"{_XLSX_NS}row":
                    continue
                if elem.attrib.get("r") != "1":
                    cid = ann = ""
                    for cell in elem:
                        col = _col_index(cell.attrib.get("r", "A1"))
                        if col == 0:
                            cid = _cell_text(cell, shared).strip()
                        elif col == 1:
                            ann = _cell_text(cell, shared).strip()
                    if cid:
                        out[cid] = ann
                elem.clear()
    return out


def parse_ozel(
    expr_path: Path = OZEL_EXPR,
    annot_path: Path = OZEL_ANNOT,
    genes: tuple[str, ...] = GENES,
) -> pd.DataFrame:
    """Parse Ozel 2021 Adult_average_expression for `genes` across all adult optic-lobe clusters."""
    annot = parse_ozel_annotations(annot_path)
    gene_idx = {g: i for i, g in enumerate(genes)}
    cols: list[str] = []
    mat: np.ndarray | None = None
    found = 0

    with zipfile.ZipFile(expr_path) as zf:
        shared = _read_shared_strings(zf)
        sheet = _sheet_path(zf, "Adult_average_expression")
        with zf.open(sheet) as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag != f"{_XLSX_NS}row":
                    continue
                r = elem.attrib.get("r")
                if r == "1":
                    # Row 1 holds cluster IDs starting at column B (col index 1) or column A
                    hdr: dict[int, str] = {}
                    for cell in elem:
                        hdr[_col_index(cell.attrib.get("r", "A1"))] = _cell_text(cell, shared).strip()
                    # Detect offset: row 1 has 199 cluster headers while data rows have gene + 199 values
                    min_col = min(hdr)
                    max_col = max(hdr)
                    cols = [hdr.get(c, str(c)) for c in range(min_col, max_col + 1)]
                    # Data rows always have gene in col 0 and cluster values in cols 1..len(cols)
                    mat = np.zeros((len(cols), len(genes)), dtype=np.float32)
                elif len(elem) > 0:
                    gname = _cell_text(elem[0], shared).strip()
                    gi = gene_idx.get(gname)
                    if gi is not None and mat is not None:
                        found += 1
                        for cell in elem[1:]:
                            ci = _col_index(cell.attrib.get("r", "B1")) - 1
                            if 0 <= ci < len(cols):
                                val = _cell_text(cell, shared)
                                if val:
                                    mat[ci, gi] = float(val)
                elem.clear()

    if mat is None:
        msg = f"failed to parse Adult_average_expression from {expr_path}"
        raise RuntimeError(msg)

    raw_ann = [annot.get(cid, cid) for cid in cols]
    clean_names = [a.rstrip("*").strip() for a in raw_ann]
    is_named = [bool(name) and not name.isdigit() for name in clean_names]

    meta_df = pd.DataFrame({
        "source": "ozel2021",
        "cluster_id": cols,
        "cell_type": clean_names,
        "n_cells": np.int32(-1),
        "is_named": is_named,
    })
    expr_df = pd.DataFrame(mat, columns=list(genes), dtype=np.float32)
    out = pd.concat([meta_df, expr_df], axis=1)
    out.attrs["genes_found"] = found
    return out


def parse_davie(
    tar_path: Path = DAVIE_TAR,
    meta_path: Path = DAVIE_META,
    genes: tuple[str, ...] = GENES,
) -> pd.DataFrame:
    """Stream Davie 2018 57k MEX counts for `genes` and aggregate log1p(CP10k) per cluster."""
    meta = pd.read_csv(
        meta_path, sep="\t", usecols=["new_barcode", "nUMI", "annotation"], low_memory=False
    )
    meta["annotation"] = meta["annotation"].astype(str)

    # Pass 1: read genes.tsv and barcodes.tsv to map 1-based MEX indices -> local gene & cell rows.
    gene_names: list[str] = []
    barcodes: list[str] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if member.name.endswith("genes.tsv"):
                raw = tf.extractfile(member)
                assert raw is not None
                gene_names = [line.split("\t")[1] for line in raw.read().decode().splitlines()]
            elif member.name.endswith("barcodes.tsv"):
                raw = tf.extractfile(member)
                assert raw is not None
                barcodes = raw.read().decode().splitlines()

    # Align metadata strictly to barcodes.tsv order (1-based column indices in matrix.mtx).
    meta_indexed = meta.set_index("new_barcode").reindex(barcodes)
    if meta_indexed["nUMI"].isna().any():
        msg = "Davie 2018 barcodes.tsv and metadata new_barcode do not fully align"
        raise ValueError(msg)
    numi = meta_indexed["nUMI"].to_numpy(dtype=np.float64)
    ann = meta_indexed["annotation"].to_numpy(dtype=object)
    inv_scale = (1e4 / numi).astype(np.float64)
    n_cells = len(barcodes)

    gene_to_local = {g: i for i, g in enumerate(genes)}
    target_by_bytes: dict[bytes, int] = {}
    for row_1idx, gname in enumerate(gene_names, start=1):
        local = gene_to_local.get(gname)
        if local is not None:
            target_by_bytes[str(row_1idx).encode("ascii")] = local

    # Dense (n_genes, n_cells) float32 log1p(CP10k) matrix (~26 MB for 114 x 56,902).
    expr = np.zeros((len(genes), n_cells), dtype=np.float32)

    # Pass 2: stream matrix.mtx (member 0 in tar -> starts immediately at byte 0).
    chunk_bytes = 16 << 20
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.name.endswith("matrix.mtx"):
                continue
            stream = tf.extractfile(member)
            assert stream is not None
            # Skip MatrixMarket header and dimension line.
            line = stream.readline()
            while line.startswith(b"%"):
                line = stream.readline()

            buf = b""
            get_local = target_by_bytes.get
            while True:
                data = stream.read(chunk_bytes)
                if not data:
                    break
                buf += data
                nl = buf.rfind(b"\n")
                if nl < 0:
                    continue
                block = buf[:nl]
                buf = buf[nl + 1 :]
                rows_g: list[int] = []
                cols_c: list[int] = []
                vals_u: list[int] = []
                for raw_line in block.split(b"\n"):
                    sp1 = raw_line.find(b" ")
                    if sp1 <= 0:
                        continue
                    gi = get_local(raw_line[:sp1])
                    if gi is None:
                        continue
                    sp2 = raw_line.find(b" ", sp1 + 1)
                    rows_g.append(gi)
                    cols_c.append(int(raw_line[sp1 + 1 : sp2]) - 1)
                    vals_u.append(int(raw_line[sp2 + 1 :]))
                if rows_g:
                    c_arr = np.asarray(cols_c, dtype=np.int32)
                    v_arr = np.asarray(vals_u, dtype=np.float64)
                    expr[np.asarray(rows_g, dtype=np.int32), c_arr] = np.log1p(
                        v_arr * inv_scale[c_arr]
                    ).astype(np.float32)
            if buf.strip():
                parts = buf.strip().split()
                gi = get_local(parts[0])
                if gi is not None:
                    ci = int(parts[1]) - 1
                    expr[gi, ci] = np.float32(np.log1p(int(parts[2]) * inv_scale[ci]))
            break

    # Aggregate mean log1p(CP10k) per annotated cluster.
    clusters, inv = np.unique(ann.astype(str), return_inverse=True)
    counts = np.bincount(inv).astype(np.int32)
    cluster_means = np.zeros((len(clusters), len(genes)), dtype=np.float32)
    for k in range(len(clusters)):
        cluster_means[k] = expr[:, inv == k].mean(axis=1)

    rows_meta: list[tuple[str, str, str, int, bool]] = [
        ("davie2018", cid, cid, int(cnt), not cid.isdigit())
        for cid, cnt in zip(clusters, counts, strict=True)
    ]
    rows_expr: list[np.ndarray] = [cluster_means]

    # Add neuronal neurotransmitter-class reference aggregates (excluding glia/hemocytes).
    neuronal = ~np.isin(ann, list(_DAVIE_NON_NEURONAL))
    nt_means: list[np.ndarray] = []
    for label, marker in _NT_AGGREGATES:
        mi = gene_to_local[marker]
        sel = neuronal & (expr[mi] > 0.0)
        if sel.any():
            nt_means.append(expr[:, sel].mean(axis=1))
            rows_meta.append(("davie2018", label, label, int(sel.sum()), True))
    if nt_means:
        rows_expr.append(np.stack(nt_means, axis=0))

    meta_df = pd.DataFrame(
        rows_meta, columns=["source", "cluster_id", "cell_type", "n_cells", "is_named"]
    )
    meta_df["n_cells"] = meta_df["n_cells"].astype(np.int32)
    expr_df = pd.DataFrame(np.vstack(rows_expr), columns=list(genes), dtype=np.float32)
    out = pd.concat([meta_df, expr_df], axis=1)
    out.attrs["genes_found"] = len(target_by_bytes)
    return out


def build(out_path: Path = OUT) -> pd.DataFrame:
    """Parse Davie 2018 + Ozel 2021 scRNA-seq atlases and write `out_path` parquet."""
    t0 = time.perf_counter()
    davie = parse_davie()
    t1 = time.perf_counter()
    ozel = parse_ozel()
    t2 = time.perf_counter()

    atlas = pd.concat([davie, ozel], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atlas.to_parquet(out_path, index=False)

    print(
        f"wrote {out_path} ({atlas.shape[0]} cell types x {len(GENES)} genes "
        f"[{len(CORE_GENES)} core + {len(GENES) - len(CORE_GENES)} NT markers])"
    )
    print(
        f"  davie2018: {len(davie)} rows ({int(davie.is_named.sum())} named), "
        f"{davie.attrs.get('genes_found', 0)}/{len(GENES)} genes found ({t1 - t0:.1f}s)"
    )
    print(
        f"  ozel2021:  {len(ozel)} rows ({int(ozel.is_named.sum())} named), "
        f"{ozel.attrs.get('genes_found', 0)}/{len(GENES)} genes found ({t2 - t1:.1f}s)"
    )

    # Cross-atlas scale verification on shared optic-lobe types.
    shared = ("Mi1", "L1", "L2", "L3", "Tm9", "C2", "C3", "Lawf1", "Lawf2")
    d_sub = davie[davie["cell_type"].isin(shared)].set_index("cell_type")[list(CORE_GENES)]
    o_sub = ozel[ozel["cell_type"].isin(shared)].groupby("cell_type")[list(CORE_GENES)].mean()
    common = sorted(set(d_sub.index) & set(o_sub.index))
    if common:
        dv = d_sub.loc[common].to_numpy().ravel()
        ov = o_sub.loc[common].to_numpy().ravel()
        r = float(np.corrcoef(dv, ov)[0, 1])
        print(
            f"  cross-atlas check ({len(common)} shared types, {len(CORE_GENES)} core genes): "
            f"Pearson r={r:.3f}, mean Davie={dv.mean():.3f} vs Ozel={ov.mean():.3f}"
        )
    return atlas


if __name__ == "__main__":
    build()
