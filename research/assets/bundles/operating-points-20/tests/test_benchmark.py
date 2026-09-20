"""Step 19A's instruments: the schedule, the four axes, the readout, the metrics, the learners."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from learn2fly.core import connectome
from learn2fly.learning import bank, benchmark, conditioning, learning, plasticity
from learn2fly.learning.benchmark import LURE, A, B
from learn2fly.validation import reflexes


def test_the_draw_keeps_a_and_its_components_out_of_the_load() -> None:
    load, novel, context = benchmark.draw()
    assert (len(load), len(novel)) == (benchmark.LOAD_N, benchmark.NOVEL_N)
    drawn = {*load, *novel, context}
    assert len(drawn) == benchmark.LOAD_N + benchmark.NOVEL_N + 1
    assert not drawn & {A, LURE, B, *benchmark.COMPONENTS}
    assert benchmark.draw() == (load, novel, context)


def test_the_schedule_holds_one_punishment_and_the_declared_order() -> None:
    load, novel, _ = benchmark.draw()
    steps = benchmark.schedule(load, novel)
    labels = [s.label for s in steps]
    punished = [s for s in steps if s.outcome == "punishment"]
    assert [(s.cues, s.label) for s in punished] == [((B,), "B punishment")]  # the welfare log
    assert labels.index("A reward") < labels.index("lure after A") < labels.index("A acquired")
    for k in range(1, benchmark.REVERSALS + 1):
        assert labels.index(f"B reversal {k}") == labels.index(f"B reward {k}") + 1
    assert [s.kind for s in steps].count("rest") == 1
    probes = {s.label: s for s in steps if s.kind == "probe"}
    assert all(s.outcome is None for s in probes.values())
    # each variability set reads where its association is expressed, before B's punishment for A
    after = labels.index("A acquired")
    assert labels[after + 1 : after + 4] == ["concentration", "silent", "context"]
    assert probes["concentration"].cues == tuple(
        benchmark.keyed(x, d) for x in (A, LURE) for d in (-1.0, 0.0, 1.0)
    )
    after = labels.index("lure after B")
    assert labels[after + 1 : after + 4] == ["B concentration", "B silent", "B context"]
    assert probes["B context"].condition == "context"
    for k in benchmark.LOADS:
        assert probes[f"load {k}"].cues == (*load[:k], A, B, LURE, *novel)
    final = [s.cues[0] for s in steps if s.label == "final"]
    assert final == [A, B, *load, LURE, *novel]
    adversarial = benchmark.schedule(load, novel, ("adversarial",))
    assert adversarial == steps[: len(adversarial)]
    assert not any(s.label.startswith("load") for s in adversarial)


def test_the_axes_count_time_reads_and_later_pairings() -> None:
    """A is paired at 75 s, after three naive tests; a probe takes no time, the rest 10 min."""
    load, novel, _ = benchmark.draw()
    got = benchmark.axes(benchmark.schedule(load, novel, ("adversarial",))).set_index("label")
    assert got.loc["A acquired", ["elapsed_s", "reads", "pairings"]].tolist() == [50, 0, 0]
    assert got.loc["A after B", ["elapsed_s", "reads", "pairings"]].tolist() == [125, 1, 1]
    assert got.loc["A return", ["elapsed_s", "reads", "pairings"]].tolist() == [375, 2, 5]
    assert got.loc["A extinguished", ["elapsed_s", "reads"]].tolist() == [550, 9]
    assert got.loc["A recovered", ["elapsed_s", "reads"]].tolist() == [575 + 600, 10]


def responses(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"y MBON05": rng.poisson(6.0, n).astype(float),
                         "y MBON11": rng.poisson(20.0, n).astype(float)})  # fmt: skip


def test_the_readout_is_standard_on_its_cohort_and_signed_by_valence() -> None:
    """Fewer avoidance spikes, MBON05, approach; fewer attraction spikes, MBON11, avoid."""
    y = responses()
    readout = benchmark.calibrate(y)
    d = readout.d(y)
    assert d.mean() == pytest.approx(0.0, abs=1e-12)
    assert d.std(ddof=1) == pytest.approx(1.0)
    base = pd.DataFrame({"y MBON05": [6.0], "y MBON11": [20.0]})
    assert readout.d(base.assign(**{"y MBON05": 3.0}))[0] > readout.d(base)[0]
    assert readout.d(base.assign(**{"y MBON11": 10.0}))[0] < readout.d(base)[0]


def test_the_learned_index_is_zero_against_an_identical_twin() -> None:
    y = responses(8).assign(cue=A, phase="test", label="A acquired", trial=3, seed=range(8))
    readout = benchmark.calibrate(responses())
    got = benchmark.learned(y, y, readout)
    np.testing.assert_array_equal(got.value, 0.0)
    np.testing.assert_allclose(got.choice, got["choice twin"])


def stream_table(values: dict[tuple[str, str], list[float]]) -> pd.DataFrame:
    return pd.DataFrame([{"label": label, "cue": cue, "seed": s, "value": v}
                         for (label, cue), vs in values.items()
                         for s, v in enumerate(vs)])  # fmt: skip


def test_the_metrics_read_the_stream_by_label() -> None:
    load, novel = list("abcdefgh"), ["n"]  # the first EARLY, 4, are read again at load 8
    table = stream_table({
        ("A acquired", A): [2.0, 2.0], ("lure after A", LURE): [1.0, 0.0],
        ("B acquired", B): [-1.0, -3.0], ("A after B", A): [2.0, 1.0],
        ("B reversal 1", B): [-1.0, -1.0], ("B reversal 2", B): [0.5, -1.0],
        ("B reversal 3", B): [0.5, -1.0], ("B reversal 4", B): [0.5, -1.0],
        ("A return", A): [2.0, 2.0], ("A extinguished", A): [1.0, 1.0],
        ("A recovered", A): [1.5, 1.0], ("concentration", A): [2.0, 2.0],
        ("concentration", benchmark.keyed(A, -1.0)): [1.0, 1.0],
        ("concentration", benchmark.keyed(A, 1.0)): [3.0, 3.0],
        ("context", A): [1.0, 1.0], ("silent", A): [4.0, 4.0],
        **{(f"load {k} acquired", c): [2.0 if k <= 4 else 1.0] * 2
           for k, c in enumerate(load, 1)},
        **{("load 4", c): [2.0, 2.0] for c in load[:4]},
        **{("load 8", c): [0.5, 0.5] for c in load[:4]}, ("load 8", "n"): [0.3, 0.3],
    })  # fmt: skip
    wide = table.pivot_table(index="seed", columns=["label", "cue"], values="value")
    got = benchmark.metrics(wide, load, novel)
    flat = wide.copy()
    flat.columns = flat.columns.to_flat_index()
    np.testing.assert_equal(benchmark.metrics(flat, load, novel), got)
    assert got["acquisition"] == 2.0
    assert got["discrimination"] == 1.5
    assert got["lure"] == 0.25
    assert got["outcome"] == -2.0
    assert got["sparing"] == 0.75
    assert got["reversed"] == 0.5  # one individual turns B positive at its second episode
    unlearned = wide.copy()
    unlearned[("B acquired", B)] = [0.0, -3.0]  # the first never learned B: nothing to reverse
    assert benchmark.metrics(unlearned, load, novel)["reversed"] == 0.0
    np.testing.assert_array_equal(benchmark.flipped(wide), [2.0, np.inf])
    assert got["return"] == 1.0
    assert got["extinction"] == 0.5
    assert got["recovery"] == 0.25
    assert got["concentration"] == 0.5  # the worse of the two decades
    assert (got["context"], got["silent"]) == (0.5, 2.0)
    assert got["load acquisition"] == 0.5  # cues 5 to 8 against cues 1 to 4
    assert got["load retention"] == 0.25  # cues 1 to 4 at load 8 against their load-4 read
    assert got["novel lures"] == pytest.approx(0.3 / 1.5)


def test_one_learner_s_interval_is_its_point() -> None:
    table = stream_table({("A acquired", A): [2.0], ("lure after A", LURE): [0.5]})
    got = benchmark.summary(table, [], []).set_index("metric")
    assert got.loc["acquisition", ["value", "lo", "hi"]].tolist() == [2.0, 2.0, 2.0]
    many = stream_table({("A acquired", A): [1.0, 2.0, 3.0, 4.0]})
    row = benchmark.summary(many, [], []).set_index("metric").loc["acquisition"]
    assert row.lo < row.value < row.hi


def test_shen_reads_before_it_writes_and_signs_the_outcome() -> None:
    phi = np.array([1.0, 1.0, 0.0])
    fly = benchmark.Shen(3)
    assert fly.trial(phi, 1) == 0.0  # the read precedes the write
    assert fly.probe(phi) > 0
    fly.trial(phi, 0)
    assert fly.probe(phi) == pytest.approx(0.02)
    fly.trial(phi, -1)
    fly.trial(phi, -1)
    assert fly.probe(phi) < 0


def test_the_coupled_store_writes_the_outcome_s_store_and_reads_back_the_other() -> None:
    phi = np.array([1.0, 0.0])
    store = benchmark.Store(2, 3)
    store.trial(phi, 1)
    np.testing.assert_allclose(store.stores[1].u[:, 0], [-1.0, 0.0])
    np.testing.assert_allclose(store.stores[-1].u[:, 0], [bank.READ_WRITE, 0.0])
    assert store.probe(phi) == pytest.approx(1.0 + bank.READ_WRITE)
    kept = store.stores[1].u.copy()
    store.probe(phi)
    np.testing.assert_array_equal(store.stores[1].u, kept)
    store.rest(4)
    assert abs(store.stores[1].u[0, 0]) < 1.0  # the chain carries it down


def test_springer_s_equations_at_their_constants() -> None:
    net = benchmark.Springer(pns=4, seed=0)
    pn = np.array([0.8, 0.5, 0.0, 0.3])
    assert net.probe(pn) == 0.0  # eq 8: the innate preference is zero by construction
    mv2, mvp2, m6, _ = net.read(np.zeros(net.KCS))
    assert (mv2, mvp2) == (0.0, 0.0)
    assert m6 == pytest.approx(-0.6 / 201)  # eq 3a is a fraction: little inhibition at MVP2 0
    kc = net.kc(pn)
    assert np.count_nonzero(kc) <= net.TOP
    before_av, before_app = net.av.copy(), net.app.copy()
    net.trial(pn, 1)
    moved = before_av - net.av
    on = kc > 0
    assert (moved[~on] == 0).all()
    pam = 1 / (1 + 10000 * np.exp(-19 * (float(kc @ before_av) - 0.6 / (1 + 200 * np.exp(
        -15 * float(kc @ before_app))) + net.R)))  # fmt: skip
    np.testing.assert_allclose(moved[on], pam * net.DELTA)
    assert (before_app - net.app)[on].max() < moved[on].max()  # rho suppresses the PPL1
    assert net.probe(pn) > 0  # rewarded: the avoidance MBON lost more
    for _ in range(40):
        net.trial(pn, -1)
    assert net.probe(pn) < 0
    assert (net.app >= 0).all()  # eq 7's floor
    assert (net.av >= 0).all()


def test_recovery_is_scored_only_where_extinction_holds() -> None:
    """A share of a loss that never happened is no recovery: 9 times nothing still misses."""
    rows = [{"metric": m, "value": v, "lo": v, "hi": v, "n": 12}
            for m, v in {"acquisition": 1.0, "discrimination": 0.5, "lure": 0.2,
                         "outcome": -1.0, "sparing": 0.9, "reversed": 1.0, "return": 0.9,
                         "extinction": 0.05, "recovery": 9.0, "concentration": 0.9,
                         "context": 0.9}.items()]  # fmt: skip
    got = dict(benchmark.criteria("x", pd.DataFrame(rows), ("adversarial",)))
    assert [ok for name, ok in got.items() if "recovery, " in name] == [False]


def test_a_probe_ending_at_its_head_reads_what_the_whole_trial_reads(
    full: connectome.Connectome,
) -> None:
    """The read window lies inside the head, so the discarded remainder changes no row."""
    circ = conditioning.circuit(full)
    rule = plasticity.Rule.new(learning.comps(full, circ), 1)
    runner = learning.Runner(circ, reflexes.PARAMS, 1, rule, learning.cue_cells(circ), circ.dans,
                             learning.RECORD, "probe")  # fmt: skip
    runner.brain.run(1000.0)  # a state to snapshot
    runner.mark()
    rows = []
    for whole in (True, False):
        runner.brain.restore(runner.snapshot)
        runner.rows, runner.trials = [], runner.pre_trials
        runner.trial("probe", "probe", stream="parity", whole=whole)
        rows.append(runner.frame())
    pd.testing.assert_frame_equal(rows[0], rows[1])


def test_probe_memory_budget_changes_batching_without_changing_reads(full, monkeypatch):
    circ = conditioning.circuit(full)
    rule = plasticity.Rule.new(learning.comps(full, circ), 2)
    cells = learning.cue_cells(circ)
    runner = learning.Runner(circ, reflexes.PARAMS, 2, rule, cells, circ.dans, learning.RECORD, "probe")
    runner.brain.run(1000.)
    runner.mark()
    code = benchmark.Codes({}, {}, {"a": cells[::2], "b": cells[1::2]}, {})
    fork, widths, rows = runner.fork, [], []

    def counted(branches):
        widths.append(branches)
        fork(branches)

    monkeypatch.setattr(runner, "fork", counted)
    for budget, expected in ((1 << 30, [2]), (2 * rule.fork_nbytes, [1, 1])):
        monkeypatch.setattr(benchmark, "PROBE_BYTES", budget)
        runner.brain.restore(runner.snapshot)
        runner.rows, runner.trials = [], runner.pre_trials
        widths.clear()
        rows.append(benchmark.run(runner, [benchmark.Step("probe", ("a", "b"), "budget")], code, {}, None))
        assert widths == expected
    # These diagnostics summarize the whole batch, so compare their global extrema separately.
    for end in ("min", "max"):
        assert getattr(rows[0][f"strength_{end}"], end)() == getattr(rows[1][f"strength_{end}"], end)()
    stats = list(runner.extremes(rule))
    pd.testing.assert_frame_equal(rows[0].drop(columns=stats), rows[1].drop(columns=stats), check_exact=True)


def test_a_share_counts_the_outcome_s_compartments_on_both_cells() -> None:
    """MBON11's punishment writes gamma-1 and pedc, so its gamma-4 contacts count for nothing."""
    plastic = pd.DataFrame({"pre": [1, 2, 1, 3], "post": [10, 10, 11, 10], "g1": [3, 1, 2, 0],
                            "pedc": [1, 0, 0, 0], "g4": [0, 50, 0, 9]})  # fmt: skip
    circ = conditioning.Circuit(None, np.array([1, 2, 3]), {"MBON11": 10}, {"MBON11": 11},
                                np.array([]), plastic)  # fmt: skip
    # B is cells 1 and 2; 6 of its 7 gamma-1 and pedc synapses come from cell 1, which A holds
    got = benchmark.shared(circ, np.array([1]), np.array([1, 2]), "MBON11")
    assert got == pytest.approx(6 / 7)
