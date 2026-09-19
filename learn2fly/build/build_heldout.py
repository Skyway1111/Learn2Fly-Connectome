"""Shiu 2024 held-out ground truth, mapped into MaleCNS types: data/shiu-2024/heldout.parquet."""

# ruff: noqa: T201 - the printed counts are the report; research/validation/heldout.md pins them

from __future__ import annotations

import re
import sys

import pandas as pd

from learn2fly import DATA

D = f"{DATA}/"
XLSX = D + "shiu-2024/supp_tables.xlsx"
OUT = D + "shiu-2024/heldout.parquet"
MN9 = ["MN9"]
ABN1, ADN1 = ["SAD093"], ["DNg62"]  # Hampel 2015 aBN1 and aDN1, by flywireType and `synonyms`
IR94E = ["LB1e"]  # research/validation/heldout.md: 11 of Shiu's 18 Ir94e GRNs are v783 LB1e
Condition = tuple[list[str], list[str], bool]  # MaleCNS types driven or silenced, readout, truth


def _v783_types(neurons: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """v783 root id -> cell_type, and cell_type -> MaleCNS types."""
    ann = pd.read_csv(
        D + "flywire-v783/Supplemental_file1_neuron_annotations.tsv",
        sep="\t", dtype=str, low_memory=False, usecols=["root_id", "cell_type"],
    )  # fmt: skip
    cell_type = ann.set_index(ann.root_id.astype("int64")).cell_type
    male = neurons.dropna(subset=["type", "flywireType"]).groupby("flywireType").type.unique()
    return cell_type, male


def required_call(cell: str) -> bool | None:
    """Supp Table 2 col 5's call: True on Yes, False on No, None where the cell carries both."""
    # Fdg reads "Yes (Flood et al., 2013) No (Shiu, Sterne et al., 2022)", one study each way,
    # so it has no ground truth and leaves the assay instead of scoring as required.
    calls = set(re.findall(r"\b(Yes|No)\b", cell))
    return None if len(calls) != 1 else calls == {"Yes"}


def _rows(assay: str, conditions: dict[str, Condition]) -> pd.DataFrame:
    rows = [(assay, name, *cond) for name, cond in conditions.items()]
    return pd.DataFrame(rows, columns=["assay", "condition", "types", "readout", "expected"])


def main() -> int:
    neurons = pd.read_parquet(D + "malecns-v1.0/neurons.parquet")
    cell_type, male = _v783_types(neurons)
    x = pd.ExcelFile(XLSX)

    def to_male(ids: list[int]) -> list[str]:
        v783 = cell_type.reindex([i for i in ids if i in cell_type.index]).dropna().unique()
        return sorted({t for ft in v783 for t in male.get(ft, [])})

    # A. Split-GAL4 screen: PER fraction under CsChrimson, Supp Table 3 col 1; MN9 fires or not.
    sez = pd.read_pickle(D + "shiu-2024/sez_neurons.pickle")  # noqa: S301 - our own download
    t3 = x.parse("Sup Table 3 Predicted MN9 vs. o", index_col=0)
    per = t3["MN9 Optogenetic Activation Rate"]
    ids = {name.lower(): v for name, v in sez.items()}  # pickle Asteroid, table asteroid
    screen = {name: (to_male(ids[name.lower()]), MN9, bool(v > 0)) for name, v in per.items()}
    unmapped = sorted(name for name, (types, _, _) in screen.items() if not types)
    screen = {k: v for k, v in screen.items() if v[0]}
    print(
        f"screen: {len(screen)} of {len(sez)} split-GAL4 types map, "
        f"{sum(v[2] for v in screen.values())} positive; unmapped: {', '.join(unmapped)}"
    )

    # B. Required for sugar PER (Shiu 2022 silencing), Supp Table 2 col 5; MN9 <= 80% of control.
    t2 = x.parse("Supplemental Table 2 Sugar Pred", index_col=0)
    calls = {name: required_call(cell) for name, cell in t2.iloc[:, 4].items() if name != "MN9"}
    contested = sorted(name for name, call in calls.items() if call is None)
    syn = neurons.synonyms.fillna("")
    silence = {
        name: (sorted(neurons.type[syn.str.contains(name, case=False, regex=False)].unique()),
               MN9, call)
        for name, call in calls.items() if call is not None
    }  # fmt: skip
    print(
        f"required: {len(silence)} sugar-circuit types, {sum(v[2] for v in silence.values())} "
        f"required, {len(contested)} with no single call excluded ({', '.join(contested)}): "
        + ", ".join(f"{k} -> {'/'.join(v[0])}" for k, v in silence.items())
    )

    # C. Grooming: JO-CE drives aBN1 and aDN1, JO-F does not drive aBN1 (imaging, Hampel 2015).
    t7 = x.parse("Supplemental Table 7A Grooming ", usecols=["flyid", "Neuron Names"])
    jo = t7.groupby(t7["Neuron Names"].str[3].map({"C": "JO-CE", "E": "JO-CE", "F": "JO-F"}))
    jo_types = {g: to_male(sub.flyid.tolist()) for g, sub in jo}
    grooming = {
        "JO-CE -> aBN1": (jo_types["JO-CE"], ABN1, True),
        "JO-CE -> aDN1": (jo_types["JO-CE"], ADN1, True),
        "JO-F -> aBN1": (jo_types["JO-F"], ABN1, False),
    }
    for g, types in jo_types.items():
        n = int(neurons.type.isin(types).sum())
        print(f"grooming: {g} {len(jo.get_group(g))} Shiu cells -> {len(types)} types, {n} cells: "
              + ", ".join(types))  # fmt: skip

    # D. Ir94e activation halves PER at 50 mM sucrose (3 of 26 vs 24 of 26), not at 1 M (20 of 26).
    t9 = x.parse("Supp Table 9A Behavioral Data, ", header=None)
    for row, label in ((4, "50 mM"), (12, "1 M")):
        block = t9.iloc[row : row + 3, [0, 5, 6]].to_numpy()
        if not str(block[0, 0]).endswith("Ir94e"):
            msg = f"Supp Table 9A row {row} is {block[0, 0]!r}, not the Ir94e block"
            raise ValueError(msg)
        print(f"Ir94e at {label} sucrose: {block[1, 2]} of {block[2, 2]} extend with Chrimson, "
              f"{block[1, 1]} of {block[2, 1]} without")  # fmt: skip
    ir94e = {"Ir94e + 20 Hz sugar": (IR94E, MN9, True), "Ir94e + 100 Hz sugar": (IR94E, MN9, False)}

    df = pd.concat(
        [_rows("screen", screen), _rows("required", silence),
         _rows("grooming", grooming), _rows("ir94e", ir94e)],
        ignore_index=True,
    )  # fmt: skip
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(df)} conditions")
    print(df.groupby("assay", sort=False).expected.agg(["size", "sum"]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
