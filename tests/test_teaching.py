"""Step 8's pure functions: the reversal arithmetic, the loop census, the optical drive."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from learn2fly.build import build_routes
from learn2fly.core import lif
from learn2fly.learning import conditioning, teaching
from learn2fly.mushroom_body import kenyon

if TYPE_CHECKING:
    from learn2fly.core import connectome


# The reversal arithmetic.


def test_nernst_reproduces_the_kc_reversal_the_representation_step_pinned() -> None:
    """Inada's 1 mM against 117 mM is `kenyon.INADA_E_I_MV` once the junction potential is added."""
    corrected = teaching.nernst(1.0, 117.0)
    assert corrected == pytest.approx(-122.35, abs=0.05)
    assert corrected + lif.JUNCTION_MV == pytest.approx(kenyon.INADA_E_I_MV, abs=0.1)


def test_nernst_is_zero_at_equal_concentrations_and_signed_for_an_anion() -> None:
    assert teaching.nernst(117.0, 117.0) == pytest.approx(0.0)
    assert teaching.nernst(1.0, 117.0) < 0  # chloride is more concentrated outside
    assert teaching.nernst(117.0, 1.0) > 0
    # A tenfold gradient is one RT/F decade, 59.16 mV at 25 C for a monovalent ion.
    assert teaching.nernst(1.0, 10.0) == pytest.approx(-59.16, abs=0.05)


def test_the_external_chloride_is_hige_and_inada_s_shared_saline() -> None:
    """117 mM: NaCl 103, KCl 3, CaCl2 1.5 and MgCl2 4, the number odour-representation.md states."""
    assert teaching.chloride(teaching.SALINE) == pytest.approx(117.0)
    assert teaching.chloride(teaching.PIPETTES["voltage clamp, KCl 1"]) == pytest.approx(1.0)
    assert teaching.chloride(teaching.PIPETTES["current clamp, CaCl2 0.1"]) == pytest.approx(0.2)


def test_only_the_qx_314_reading_puts_the_reversal_above_the_hold() -> None:
    table = teaching.reversals().set_index("pipette")
    assert table.loc[teaching.PINNED_PIPETTE, "model_frame_mv"] < conditioning.HOLD_MV
    assert table.loc["current clamp, CaCl2 0.1", "model_frame_mv"] < conditioning.HOLD_MV
    assert table.loc[teaching.QX_PIPETTE, "model_frame_mv"] > conditioning.HOLD_MV
    assert table.below_hold.sum() == 2
    assert teaching.pinned_reversal() == pytest.approx(-109.35, abs=0.05)


def test_the_driving_force_at_the_hold_does_not_depend_on_the_frame() -> None:
    """The junction potential shifts the hold and the reversal together, so their gap is fixed."""
    table = teaching.reversals().set_index("pipette")
    uncorrected = conditioning.HOLD_MV - table.loc[teaching.PINNED_PIPETTE, "model_frame_mv"]
    corrected = (conditioning.HOLD_MV - lif.JUNCTION_MV) - table.loc[
        teaching.PINNED_PIPETTE, "e_cl_mv"
    ]
    assert uncorrected == pytest.approx(corrected)
    assert uncorrected > 0  # at Hige's hold the shunt carries an outward current


def test_the_reversal_seam_is_one_family_row_and_restores_both_tables(
    full: connectome.Connectome,
) -> None:
    """The preparation is `E_I_FAMILY`'s MBON05 row; the network arm is `lif.E_I`; both restore."""
    circ = conditioning.circuit(full)
    kept, rows = lif.E_I, dict(lif.E_I_FAMILY)
    pinned = teaching.pinned_reversal()
    mbon05, apl = circ.outputs[conditioning.PRIMARY], circ.sub.select(["APL"])[0]
    with teaching.reversal(pinned):
        assert lif.E_I == kept
        assert lif.E_I_FAMILY[teaching.REVERSAL_SCOPE] == pytest.approx(pinned)
        e_i = lif.by_family(circ.sub, lif.E_I_FAMILY, lif.E_I)
        assert e_i[mbon05] == pytest.approx(pinned)
        assert e_i[apl] == kept  # the APL, and every cell outside the family, keeps the network's
        # The clamp read takes the probed cell's own reversal, as `conditioning.read` hands it.
        g = np.array([[0.0], [1.0], [0.0], [0.0]])
        assert lif.clamp_current(g, conditioning.HOLD_MV, e_i[mbon05])[0] == pytest.approx(
            -(pinned - conditioning.HOLD_MV)
        )
    assert lif.E_I == kept
    assert lif.E_I_FAMILY == rows
    with teaching.reversal(pinned, None):  # the declared comparison arm moves the constant
        assert lif.E_I == pytest.approx(pinned)
        assert lif.E_I_FAMILY == rows
    assert lif.E_I == kept
    with teaching.reversal(None):
        assert lif.E_I == kept
        assert lif.E_I_FAMILY == rows


# The loop census, against the graph it is read from.


@pytest.fixture(scope="module")
def table(full: connectome.Connectome):  # noqa: ANN201 - the census frame
    return teaching.loops(full)


def test_the_census_counts_every_mbon_to_compartment_dan_synapse(
    full: connectome.Connectome, table
) -> None:  # noqa: ANN001
    """Its totals equal a direct `Connectome.synapses` count on the same two sets."""
    types = full.neurons.type.to_numpy().astype(str)
    mbons = np.flatnonzero(np.char.startswith(types, "MBON"))
    for dan in (teaching.ALPHA1["dan"], *conditioning.DANS):
        want = full.synapses(mbons, full.select([dan]))
        assert table[table.dan == dan].synapses.sum() == pytest.approx(want)
    assert (table.ipsi_synapses <= table.synapses).all()
    assert set(table.sign.unique()) <= {-1.0, 1.0}  # one transmitter per type, so one sign


def test_ichinose_s_alpha1_loop_is_present_and_ipsilateral(table) -> None:  # noqa: ANN001
    """MBON-alpha1 onto PAM-alpha1, the loop Ichinose 2015 blocks, exists in MaleCNS."""
    row = table[(table.mbon == teaching.ALPHA1["mbon"]) & (table.dan == teaching.ALPHA1["dan"])]
    assert len(row) == 1
    assert row.iloc[0].nt == "glutamate"
    assert row.iloc[0].synapses > 0
    assert row.iloc[0].ipsi_synapses / row.iloc[0].synapses > 0.9


def test_the_gamma4_loop_is_mbon05_s_and_it_crosses_the_midline(table) -> None:  # noqa: ANN001
    g4 = table[table.mbon.isin(conditioning.OUTPUTS) & table.dan.isin(conditioning.DANS)]
    by_mbon = g4.groupby("mbon").synapses.sum()
    assert by_mbon.idxmax() == conditioning.PRIMARY
    assert by_mbon[conditioning.PRIMARY] > 5 * by_mbon.drop(conditioning.PRIMARY).sum()
    primary = g4[g4.mbon == conditioning.PRIMARY]
    assert (primary.sign < 0).all()  # glutamate, inhibitory under connectome.SIGN
    assert primary.ipsi_synapses.sum() / primary.synapses.sum() < 0.1


def test_the_summary_covers_the_gamma_dans_and_splits_by_polarity(table) -> None:  # noqa: ANN001
    out = teaching.loop_summary(table)
    assert set(out.index) == set(teaching.GAMMA_DANS)
    assert (out.excitatory + out.inhibitory).sum() == pytest.approx(
        table[table.dan.isin(teaching.GAMMA_DANS)].synapses.sum()
    )
    assert out.loc["PAM08", "compartment"] == conditioning.GAMMA4


# The optical drive and the probe seam.


def test_the_optical_probe_lights_each_pulse_and_forces_no_spike() -> None:
    """`conditioning.optical` at OPTICAL_NS is a conductance, so the DAN keeps its threshold."""
    dans = np.array([0, 1], np.int32)
    light = conditioning.optical(dans, 100.0, teaching.OPTICAL_NS)
    steps = lif.Params(0.0565).steps(conditioning.pulse_times(100.0)[-1] + 100.0)
    p = lif.Params(0.0565)
    assert lif._raster(2, light, steps, p.dt, 0)[1].size == 0  # noqa: SLF001 - the session's draw
    idx, g = lif.drive(light, steps, p.dt)
    assert idx.tolist() == dans.tolist()
    lit = conditioning.PULSES * p.steps(conditioning.PULSE_MS)
    assert (g > 0).sum(axis=1).tolist() == [lit, lit]
    assert g.max() == teaching.OPTICAL_NS
    assert teaching.OPTICAL_NS in conditioning.OPTICAL_NS  # the level circuit-baseline.md read


def test_the_half_firing_regime_brackets_the_baseline_s_measured_level() -> None:
    """circuit-baseline.md's table reads 0.50, 0.51, 0.45 and 0.45 spikes per cell at 2 nS."""
    assert teaching.BASELINE_FIRING == (0.45, 0.51)
    low, high = teaching.HALF_FIRING
    assert low < teaching.BASELINE_FIRING[0] <= teaching.BASELINE_FIRING[1] < high
    # A 2.2 ms refractory period outlasts a 1 ms pulse, so no cell can fire twice in one.
    assert high <= 1.0
    assert lif.Params(0.0565).refractory > conditioning.PULSE_MS


def test_the_probe_seam_adds_dans_without_moving_the_plastic_set(
    full: connectome.Connectome,
) -> None:
    circ = conditioning.circuit(full)
    run = teaching.probed(circ)
    assert run.plastic is circ.plastic  # the rule's edges and roles do not move
    assert run.sub is circ.sub
    added = [t for t in run.outputs if t not in circ.outputs]
    gamma4 = [t for t in added if "#" in t]
    loop = [t for t in added if " " in t]
    assert len(gamma4) == 2 * teaching.DAN_PROBES
    assert sorted(t.split()[0] for t in loop) == sorted(teaching.LOOP_DANS)
    types = circ.sub.neurons.type.to_numpy()
    for name in gamma4:
        cell = run.outputs[name]
        assert cell in circ.dans
        assert types[cell] == name.split("#")[0]
    for name in loop:  # one cell per other compartment, none of them a gamma-4 reinforcement cell
        assert types[run.outputs[name]] == name.split()[0]
        assert run.outputs[name] not in circ.dans
    probe = conditioning.probe(run)
    assert len(probe) == len(set(probe)) == len(conditioning.probe(circ)) + len(added)
    assert probe[: len(circ.outputs)] == conditioning.probe(circ)[: len(circ.outputs)]


def test_scaled_moves_only_the_named_edges_and_keeps_the_reference_anatomy(
    full: connectome.Connectome,
) -> None:
    circ = conditioning.circuit(full)
    apl, outputs = circ.sub.select(["APL"]), np.array([circ.outputs[t] for t in ("MBON05",)])
    arm = teaching.scaled(circ.sub, apl, outputs, 0.1)
    hit = np.isin(circ.sub.pre, apl) & np.isin(circ.sub.post, outputs)
    assert hit.any()
    assert np.allclose(arm.weight[hit], circ.sub.weight[hit] * 0.1)
    assert np.array_equal(arm.weight[~hit], circ.sub.weight[~hit])
    # `in_synapses` is anatomy, as `silenced` keeps it, so every cell's resistance is unchanged.
    assert np.array_equal(arm.in_synapses, circ.sub.in_synapses)
    assert np.array_equal(lif.resistance(arm), lif.resistance(circ.sub))
    assert teaching.apl_arm(circ, 1.0) is circ.sub


def test_the_pam_cluster_carries_the_inhibitory_glutamate_receptor_prior() -> None:
    """The wrong-sign audit: Davie 2018 calls GluClalpha on PAM above `build_routes.EXPRESSED`."""
    out = teaching.receptor_prior()
    assert (
        out.loc[out.index.get_level_values("cluster") == "PAM", ("GluClalpha", "fraction")].iloc[0]
        > build_routes.EXPRESSED
    )
    assert set(out.columns.get_level_values(0)) == {"GluClalpha", "VGlut", "mGluR"}
    # The gene list holds no ionotropic excitatory glutamate receptor, so a low call is silence.
    assert not any("Nmdar" in g or "Kai" in g for gs in build_routes.GENES.values() for g in gs)


def test_the_scope_of_each_reversal_arm_is_counted(full: connectome.Connectome) -> None:
    """The network arm reaches every GABA-receiving cell; the preparation reaches MBON05 alone."""
    circ = conditioning.circuit(full)
    out = teaching.scope(circ.sub)
    assert "Kenyon_Cell" in out.index
    assert {"MBON", "DAN"} <= set(out.index)
    gaba = (circ.sub.neurons.nt == "gaba").to_numpy()
    onto = np.bincount(circ.sub.post, np.abs(circ.sub.weight) * gaba[circ.sub.pre], circ.sub.n)
    assert out.cells.sum() == (onto > 0).sum()
    assert out.gaba_synapses.sum() == pytest.approx(onto.sum())
    local = teaching.scope(circ.sub, teaching.REVERSAL_SCOPE)
    assert set(local.index) == {"MBON"}
    assert local.cells.sum() == lif.family(circ.sub, teaching.REVERSAL_SCOPE).sum() <= 2
