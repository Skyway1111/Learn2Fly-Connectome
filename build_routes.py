"""The atlases' receptor complement per cell type joined to MaleCNS: the route prior per family."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

import connectome

ATLASES = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/atlases/"
TARGETS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/routes/receptors.parquet"
# Davie 2018 (GEO GSE107451): the annotated 57k-cell 10x brain, a Matrix Market count matrix with
# its genes, barcodes and per-cell annotation, and the metadata with each cell's UMI total.
DAVIE = "GSE107451_57k_DGEM_MEX.tar.gz"
DAVIE_META = "GSE107451_DGRP-551_w1118_WholeBrain_57k_Metadata.tsv.gz"
# Özel 2021 (GSE142787): log-normalised averages per numbered cluster and stage; the names are
# Nature's Supplementary Table 1 (MOESM4), a `*` a less confident call, a number unannotated.
OZEL = "GSE142787_Log_normalized_average_expression.xlsx"
OZEL_SHEET = "Adult_average_expression"
OZEL_ANNOTATION = "ozel_MOESM4.xlsx"
# The receptor and transmitter genes, FlyBase symbols, by what they say about a route.
GENES = {
    "nicotinic": ["nAChRalpha1", "nAChRalpha2", "nAChRalpha3", "nAChRalpha4", "nAChRalpha5",
                  "nAChRalpha6", "nAChRalpha7", "nAChRbeta1", "nAChRbeta2", "nAChRbeta3"],
    "muscarinic": ["mAChR-A", "mAChR-B", "mAChR-C"],
    "gaba_a": ["Rdl", "Lcch3", "Grd"],
    "gaba_b": ["GABA-B-R1", "GABA-B-R2", "GABA-B-R3"],
    "glucl": ["GluClalpha"],
    "mglur": ["mGluR"],
    "gap": ["shakB", "ogre", "Inx2", "Inx3", "Inx5", "Inx6", "Inx7"],
    "transmitter": ["VAChT", "ChAT", "Gad1", "VGlut", "ple", "Tdc2", "Trh", "Vmat"],
}  # fmt: skip
SYMBOLS = {
    g.lower(): g for genes in GENES.values() for g in genes
}  # sightline-ok: 26 - the lower-cased lookup of GENES
# A cluster carries a gene when half its cells have a count (Davie); at a fifth every reached
# cluster carries every class, since 10x reads a few counts of most receptors in most neurons.
EXPRESSED = 0.5
# Özel's log-normalised average at which a cluster's own transmitter gene alone reads as carried:
# Mi1's VAChT 2.04 against C2's 0.35, C3's Gad1 4.0, Mi9's VGlut 4.1; receptors sit 0.2 to 5.
EXPRESSED_MEAN = 2.0
# Atlas annotation -> MaleCNS neurons: a regex on `type`, or a (column, value) family key.
# Davie's central brain resolves by family; both atlases' optic-lobe clusters resolve by type.
ATLAS_TO_MALECNS = {
    "G-KC": r"^KCg-", "A/B-KC": r"^KCab-", "A/B*-KC": r"^KCa'b'-", "MBON": ("class", "MBON"),
    "PAM": r"^PAM", "Dopaminergic": ("class", "DAN"), "Olfactory_projection_neurons": ("class", "ALPN"),
    "adPN": r"_adPN$", "adPN/C15": r"_adPN$", "adPN/kn": r"_adPN$", "adPN/C15&kn": r"_adPN$",
    "adPN/kn&CG31676": r"_adPN$", "lPN": r"_lPN$", "lPN/CG31676": r"_lPN$", "lPN/unpg": r"_lPN$",
    "T4/T5": r"^T[45][a-d]$", "T1": r"^T1$", "T2": r"^T2a?$", "T3": r"^T3$", "Mi1": r"^Mi1$",
    "Tm5c": r"^Tm5c$", "Tm5ab": r"^Tm5[ab]$", "Tm1/TmY8": r"^(Tm1|TmY8)$", "Tm9": r"^Tm9$",
    "TmY14": r"^TmY14$", "C2": r"^C2$", "C3": r"^C3$", "Lawf1": r"^Lawf1$", "Lawf2": r"^Lawf2$",
    "L1": r"^L1$", "L2": r"^L2$", "L3": r"^L3$", "L4/L5": r"^L[45]$", "Lamina_monopolar": r"^L[1-5]$",
    "Dm8/Dm11": r"^Dm(8|11)$", "Dm9": r"^Dm9$", "Pm1/Pm2": r"^Pm[12]$", "Pm3": r"^Pm3$",
    "Pm4": r"^Pm4$", "Pm1/Pm2/Pm3": r"^Pm[123]$", "Photoreceptors": r"^R[1-8]",
    # Özel's names that are not MaleCNS type names
    "PR": r"^R[1-8]", "T4-5a/b": r"^T[45][ab]$", "T4-5c/d": r"^T[45][cd]$", "Dm8": r"^Dm8",
    "Dm3": r"^Dm3", "Tm9d": r"^Tm9$", "Tm9v": r"^Tm9$", "Pm2": r"^Pm2", "LC14": r"^LC14",
}  # fmt: skip


def davie() -> pd.DataFrame:
    """Per annotation and gene: the mean log-normalised count, the fraction with a count, cells."""
    with tarfile.open(ATLASES + DAVIE) as tar:
        return _davie(tar)


def _davie(tar: tarfile.TarFile) -> pd.DataFrame:
    names = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
    genes = pd.read_csv(tar.extractfile(names["genes.tsv"]), sep="\t", header=None)
    symbol = genes.iloc[:, -1].fillna("").astype(str)
    wanted: dict[int, str] = {}  # Matrix Market row (1-based) -> symbol, the first of a duplicate
    for i, s in enumerate(symbol):
        if s.lower() in SYMBOLS and SYMBOLS[s.lower()] not in wanted.values():
            wanted[i + 1] = SYMBOLS[s.lower()]
    barcodes = pd.read_csv(tar.extractfile(names["barcodes.tsv"]), sep="\t", header=None)[0]
    meta = pd.read_csv(ATLASES + DAVIE_META, sep="\t").set_index("new_barcode")
    cells = pd.DataFrame({"barcode": barcodes.to_numpy()})
    cells["annotation"] = meta.annotation.reindex(cells.barcode).to_numpy()
    cells["umi"] = meta.nUMI.reindex(cells.barcode).to_numpy()
    print(f"Davie 2018: {len(genes):,} genes, {len(cells):,} cells, {len(wanted)} of "
          f"{len(SYMBOLS)} receptor and transmitter genes found: "
          + ", ".join(sorted(wanted.values())))  # fmt: skip
    reader = pd.read_csv(
        tar.extractfile(names["matrix.mtx"]), sep=" ", comment="%", header=None,
        names=["gene", "cell", "count"], chunksize=5_000_000, skiprows=2,
    )  # fmt: skip
    counts = pd.concat([chunk[chunk.gene.isin(wanted)] for chunk in reader], ignore_index=True)
    counts["gene"] = counts.gene.map(wanted)
    counts["cell"] = counts.cell - 1
    counts["annotation"] = cells.annotation.to_numpy()[counts.cell]
    counts["log"] = np.log1p(counts["count"] / cells.umi.to_numpy()[counts.cell] * 1e4)
    size = cells.groupby("annotation").size()
    rows = []
    for (ann, gene), g in counts.groupby(["annotation", "gene"]):
        n = size[ann]
        rows.append(("davie", ann, gene, g["log"].sum() / n, len(g) / n, int(n)))
    return pd.DataFrame(rows, columns=["atlas", "cluster", "gene", "mean", "fraction", "cells"])


def ozel() -> pd.DataFrame:
    """Per adult cluster and gene: Özel's log-normalised average; no per-cell fraction."""
    from openpyxl import load_workbook  # noqa: PLC0415 - the one reader of the workbook

    table = load_workbook(ATLASES + OZEL_ANNOTATION, read_only=True)["Annotation"]
    named = {}
    for number, annotation, *_ in list(table.iter_rows(values_only=True))[1:]:
        if number is not None and str(annotation).strip() != str(number).strip():
            named[str(number).strip()] = str(annotation).strip().rstrip("*")
    sheet = load_workbook(ATLASES + OZEL, read_only=True)[OZEL_SHEET]
    rows = sheet.iter_rows(values_only=True)
    header = [str(h) for h in next(rows)]
    hits = {}
    for row in rows:
        if row and str(row[0]).lower() in SYMBOLS:
            hits[SYMBOLS[str(row[0]).lower()]] = row[1:]
    print(f"Özel 2021: {len(header) - 1} adult clusters, {len(named)} annotated, {len(hits)} of "
          f"{len(SYMBOLS)} receptor and transmitter genes found")  # fmt: skip
    out = pd.DataFrame(
        [(named[cluster], gene, float(v or 0.0))
         for gene, values in hits.items()
         for cluster, v in zip(header[1:], values, strict=False) if cluster in named],
        columns=["cluster", "gene", "mean"],
    )  # fmt: skip
    # two clusters with one annotation (T1's 1 and 2) average
    out = out.groupby(["cluster", "gene"], as_index=False)["mean"].mean()
    return out.assign(atlas="ozel", fraction=np.nan, cells=np.nan)[
        ["atlas", "cluster", "gene", "mean", "fraction", "cells"]
    ]


def malecns_cells(c: connectome.Connectome, cluster: str) -> np.ndarray:
    """The MaleCNS neurons an atlas cluster names: its mapping, else its name as a type."""
    key = ATLAS_TO_MALECNS.get(cluster, f"^{re.escape(cluster)}$")
    if isinstance(key, tuple):
        return np.flatnonzero((c.neurons[key[0]] == key[1]).to_numpy())
    return np.flatnonzero(c.neurons.type.fillna("").str.match(key).to_numpy())


def carries(df: pd.DataFrame) -> pd.DataFrame:
    """Per atlas and cluster, whether each gene class is expressed, by the atlas's read."""
    on = np.where(df.atlas == "davie", df.fraction >= EXPRESSED, df["mean"] >= EXPRESSED_MEAN)
    klass = {g: k for k, genes in GENES.items() for g in genes}
    df = df.assign(on=on, klass=df.gene.map(klass))
    wide = df.groupby(["atlas", "cluster", "klass"]).on.any().unstack("klass")  # noqa: PD010 - a reshape
    return wide.fillna(value=False)


def print_feasibility(c: connectome.Connectome, df: pd.DataFrame) -> None:
    """Which MaleCNS neurons each atlas reaches, and the genes each reached cluster carries."""
    on = np.where(df.atlas == "davie", df.fraction >= EXPRESSED, df["mean"] >= EXPRESSED_MEAN)
    klass = {g: k for k, genes in GENES.items() for g in genes}
    carried = df[on].assign(klass=df.gene.map(klass)[on])
    total = c.in_synapses.sum()
    for atlas in ("davie", "ozel"):
        clusters = df[df.atlas == atlas].cluster.unique()
        reached, rows = np.zeros(c.n, bool), []
        for cluster in clusters:
            idx = malecns_cells(c, cluster)
            if idx.size:
                reached[idx] = True
                genes = carried[(carried.atlas == atlas) & (carried.cluster == cluster)]
                rows.append((cluster, idx.size, genes.groupby("klass").gene.apply(list).to_dict()))
        print(f"\n{atlas}: {len(rows)} of {clusters.size} clusters name MaleCNS neurons, "
              f"{reached.sum():,} neurons, {c.in_synapses[reached].sum() / total:.1%} of the graph's "
              f"input synapses; per cluster the genes carried by half its cells (Davie) or at a "
              f"log-normalised average of {EXPRESSED_MEAN} (Özel)")  # fmt: skip
        for cluster, n, genes in sorted(rows, key=lambda r: -r[1]):
            print(f"  {cluster:30s}{n:7d}  " + "; ".join(
                f"{k}: {' '.join(g.replace('nAChR', '') for g in genes[k])}" if k in genes
                else f"{k}: -" for k in GENES))  # fmt: skip
    print(
        "\nthe route prior: a cholinergic input onto a cluster without a nicotinic subunit is no "
        "fast route; a GABA input without Rdl, Lcch3 or Grd is GABA-B alone; a glutamate input "
        "without GluClalpha is not an inhibitory conductance; shakB names a gap-junction limb"
    )


def main() -> int:
    c = connectome.load()
    df = pd.concat([davie(), ozel()], ignore_index=True)
    Path(TARGETS).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TARGETS, index=False)
    print(f"{len(df):,} rows -> {TARGETS}")
    print_feasibility(c, df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
