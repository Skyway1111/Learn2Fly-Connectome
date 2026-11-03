# Matched arms: the functional floor's attribution, step 24

Shiu 2024's model against the reference on the held-out feeding assays
([held-out](heldout.md), [contract](contract.md) rows `heldout.*`), arm by arm. Status: the
regression is attributed. No repair identity exists yet, so step 24 stays open.
`learn2fly.validation.matched` holds every arm. Logs and tables are in `data/matched-24/`.

| Block | Command (`python -m learn2fly.validation.matched ...`) | Wall | Record |
|---|---|---|---|
| Supp Table 3 on v630 | `table3` | 27 min | `table3.log` |
| His model on MaleCNS, his protocol | `his` | 31 min | `his.log`, `his-his-*.parquet` |
| His model on MaleCNS, contract protocol | `contract --seeds 6` | 74 s | `contract.log`, `his-contract.parquet` |
| The gate under his model | `gate --seeds 6` | 2 min | `gate.log`, `gate-shiu.parquet` |
| A candidate screened, staged | `screen <spec> [<spec> ...]` | 2 to 16 s each, 46 s in f64 |
| An arm in `lif`'s kernel | `arm <spec> --seeds 3` | 1 to 7 min | `ladder-singles.log`, `inhibition.log`, `adaptation.log`, `ladder-*.parquet` |
| Relay voltages to MN9 | `pathway <spec> --seeds 3` | minutes | `pathway-threshold-alpha.log` |
| Where activity lives | `onset <spec>` | 1 min | `onset.log` |

Run every block under `core.limited --ram-gb 10 --reserve-gb 4`, one arm per process. The
scratch harness `matched` now holds wrote every log except `onset.log`, which is the CLI's.
An arm spec is `ref` or `his` with `+feature` or `-feature` tokens, then `@th=` (mV over rest),
`@inh=` (`inh_ratio`), `@alpha=` (the size rule's power) or `@adapt=` (see below).
An arm's runs cap at 2M records each. A censored seed is an ignited brain, about 12 Hz per cell.

`screen` is the fast read. Each seed settles one baseline, and every condition is forked from it
(`Session.fork`), so a 0.6 s trial no longer carries its own 1 s baseline. Up to 18 brains run per
launch. It stops at the first failed stage:
- **A:** rest and sugar at 100 and 20 Hz. It fails on ignition (the record cap or the gate's
  10 Hz) or on MN9 under 5 Hz on any seed.
- **B:** every screen, grooming and Ir94e condition.

It reads the reference's screen at 0.538 with the same single hit as the contract. The required
assay needs a silenced graph per type, so it stays with `arm`.

## Shiu's model, reimplemented

Model result. `matched.simulate` is his `model.py` as Brian2 runs it, with the exact linear
update. An input landing during refractory is dropped, Brian2's `unless refractory` gate.
His activation is a 68.75 mV Poisson kick onto `v`, and both `v` and `g` reset at a spike.
On his v630 graph and protocol (30 runs of 1 s), 21 right sugar GRNs at 100 Hz reproduce Supp
Table 1A at r 0.9995. His screen reproduces Supp Table 3 with 105 of 106 calls at 50 Hz
(r 0.990 left, 0.985 right) and 103 of 106 at 100 Hz (r 0.9996, 0.9995). It runs 0.11 to
0.25 s per trial-second on the RTX 5080.

## The rows and the attribution

Balanced accuracy, mean over seeds. "Shiu" is his published column, `heldout.shiu`.

| Arm | Screen | Required | Grooming | Ir94e | Mean |
|---|---:|---:|---:|---:|---:|
| Shiu 2024, published, v630 | 0.829 | 0.583 | 0.500 | 1.000 | 0.728 |
| His model, MaleCNS, his protocol, left sugar | 0.747 | 0.583 | 0.500 | 0.500 | 0.583 |
| His model, MaleCNS, his protocol, both sides | 0.747 | 0.500 | 0.500 | 1.000 | 0.687 |
| His model, MaleCNS, contract protocol, 6 seeds | 0.818 | 0.417 | 1.000 | 1.000 | 0.809 |
| His model, no `g` reset, 6 seeds | 0.813 | 0.333 | 0.917 | 0.833 | 0.724 |
| His recipe in `lif`'s kernel, 3 seeds | 0.698 | 0.361 | 1.000 | 1.000 | 0.765 |
| Reference, 3 seeds | 0.538 | 0.583 | 0.500 | 0.500 | 0.530 |

**Graph and mapping (observation).** Shiu's published screen calls 9 of 13 positives and 3 of
86 negatives. Marge (GNG097), phantom (GNG229), tentacular (GNG129) and usnea (GNG175) have
no excitatory two-hop route to MN9 in v630 or MaleCNS, and both his calls and every arm here
miss them. On MaleCNS under his protocol, his model keeps the 9 positives and adds false
positives: seagull, kitty and puddle fire MN9 at 4 to 44 Hz, and 14 more fire below 1 Hz.
Graph and mapping cost 0.082 on the screen and nothing in positives.

**The four unreachable positives point at a missing state, not the graph (observation and
hypothesis).** All four are inhibitory. Three inhibit MN9's own inhibitors:
- tentacular: 118 x 20 synapses through GNG088, and 24 x 355 through GNG095;
- phantom: 58 x 5 through GNG017;
- marge: 7 x 20 through GNG088.

Usnea's disinhibitory route is 19 synapses wide, which fits Shiu's neuropeptide account of it
apart from his basal-inhibition account of phantom and tentacular. Disinhibition releases MN9 only
if those inhibitors fire at rest. At the reference's rest they fire 0 Hz, and 0.23% of unforced
cells fire at all, so no parameter of either model reaches these rows. The hypothesis is tonic
SEZ inhibition onto MN9. It predicts that GNG095, GNG088 and GNG017 are active in the screen's
flies and that silencing them extends the proboscis.

**Protocol (model result).** The contract reads one 0.5 s trial per seed, and his read pools 30
1 s trials. Pooling turns 0.03 Hz MN9 rates into calls. Under the contract's read, his model on
MaleCNS reaches 0.818 (seeds 0.790 to 0.835), so the protocol returns 0.071 of the graph's loss.
Required reads 0.583 with left sugar and 0.500 with both sides under his protocol, and 0.417
under the contract's.

**Dynamics (model result).** The remaining 0.28 lies between his model on MaleCNS (0.818) and
the reference (0.538) under one protocol. Within it, his recipe in this kernel loses 0.12 against
his code. Zeroing KC-to-KC returns 0.02 of that (`+routes`, 0.719), since MaleCNS's Kenyon-cell
recurrence ignites the mushroom body under his recipe in both codes, more strongly here. The
rest is not attributed: forced spikes against his kicks, `g` kept through a spike (0.005), and
f32 event order. The reference's features carry the remaining 0.16, named below.

## The ladder: the reference's features one at a time

His recipe in `lif`'s kernel keeps his per-synapse drive. Shiu's 0.275 mV equals the reference's
1,262 / N mV at N = 4,588 (`matched.ANCHOR_N`), so no arm tunes a gain. His current synapse
is the conductance limit: rests and thresholds shift 1e5 mV below both reversals, in f64.

| Feature | Added to his recipe: screen | Removed from the reference: screen |
|---|---:|---:|
| none | 0.698 | 0.538 |
| signs (modulatory spikes reach no membrane) | 0.735 | 0.577 |
| terminals (sensory cells forced) | 0.711 | 0.520 |
| spontaneous sensory drive | 0.514, silent | 0.537 |
| conductance form, E_I -60 mV | 0.703, ignites | 0.528 |
| threshold 20 mV over rest, his 7 | 0.612, silent | ignites |
| size rule R = R_X_N / N | 0.637, ignites | 0.535 |
| families | 0.697 | 0.538 |
| routes (KC-to-KC zero) | 0.719 | 0.500, ignites |
| graded APL | 0.710 | 0.538 |
| ORN depression | 0.700 | 0.538 |

Required, grooming and Ir94e for every arm are in `ladder-*.parquet`.

- **The threshold silences.** At 20 mV over rest, his recipe loses G2N_1, clavicle, Fdg,
  rattle and FMIn, and MN9 goes silent under 20 Hz sugar.
- **The conductance form and the size rule each ignite at his 7 mV.** Negatives drive MN9 at
  150 to 240 Hz with the conductance form and at 20 to 200 Hz with the size rule.
- **His recipe with the spontaneous drive goes silent by unbounded inhibition (model result).**
  A current synapse has no reversal floor, so the sensory background holds MN9 40 to 65 mV
  under rest. This is an artifact of the combination, and removing the drive from the
  reference changes nothing.
- **No single removal restores the reference's positives.** Removing the threshold ignites it.
  The to-do's first suspect, the size rule, is not the cause alone (0.535 without it).
- **Diatom is serotonergic.** Its relays read 0.000 mV, because modulatory spikes reach no
  membrane. The 0.04 the signs arm gains is diatom.

## Pathways at the reference

`pathway ref`. Each positive was driven at 50 Hz and four excitatory relays per positive were
probed: the strongest by synapses from the type times synapses onto MN9.

- **Roundup, the one positive the reference keeps.** Its relays sit 6 to 9 mV over rest on
  average, with a 16.5 to 19 mV p99 against the 20 mV threshold. MN9 fires 7 to 14 Hz.
- **The seven silent positives with routes.** Most relays sit 1 to 6 mV over rest, with a 3 to 15
  mV p99. Three reach threshold: rattle's GNG029 at 16 Hz, FMIn's GNG537 at 10 Hz and Fdg's
  GNG148 at 1.3 Hz. They carry 2, 58 and 5 synapses onto MN9, which stays within 0.6 mV of
  rest.
- **MN9's two cells are unequal.** They have 6,012 and 556 input synapses, the second probably a
  truncated reconstruction, so the size rule gives it 11 times the resistance.
- **Excitation is short; inhibition is not the brake.** Inhibitory R gi is 0.000 to 0.10
  against R ge of 0.02 to 0.5. The shortfall is excitation summed against a 20 mV distance.

## The window: no single dynamics knob opens it

| Arm | Screen | What happens |
|---|---:|---|
| `ref@th=18`, sugar | not scored | climbs to 13 Hz a cell by 700 ms, MN9 125 and 138 Hz; rest quiet |
| `ref@th=16`, 13, 10 | censored | ignites under sugar, every seed |
| `ref@alpha=0.5` | 0.537 | silent positives |
| `ref@inh=3`, `ref@inh=6.5` | 0.538 | silent positives |
| `ref@th=13@inh=6.5` | 0.574 | G2N_1, clavicle and bract on some seeds. Basket, haystack, mandala, mime and trumpet at 40 to 80 Hz. One seed's MN9 fires about 4 Hz under any type |
| `ref@th=13@inh=3`, `ref@th=10@inh=6.5` | 0.500 | MN9 at 5 to 140 Hz under every type |
| `ref@th=7@inh=6.5` | censored | ignites |
| `ref@th=13` or 10 or 7, `@adapt=0.01` to 0.3 | censored | relaxation oscillation |

**Ignition starts under the stimulus, in the SEZ (model result).** At 16 and 18 mV the rest stays
quiet: 1,617 and 1,020 unforced spikes in 2 s, mostly cb_intrinsic. Under 100 Hz sugar, GNG and DNg/DNge
premotor types cross 100 to 250 Hz 10 to 30 ms after onset, against 0 to 50 Hz at 20 mV. The
whole brain follows by 300 ms, the optic lobe carrying the most spikes, and stays ignited
after sugar ends. The circuit the weak positives need is the one that runs away.

**Inhibition (model result).** E_I -60 mV stands on Wilson and Laurent 2005's PN bound
([physiology sources](../olfaction/physiology-sources.md) "Conductances"), so inhibition at the
-52 mV rest has 8 mV of driving force against excitation's 52. Raising the unsourced
per-contact inhibitory conductance to 6.5 times the excitatory one matches Shiu's balance at
rest. It stops ignition at 13 mV, where rest runs 0.085 Hz a cell and sugar drives MN9 at 18 Hz,
but not at 7. It separates no positive from the negatives that drive MN9 harder.

**Adaptation (model result).** `matched.adapted` gives each unforced, non-modulatory cell an
autapse on the existing slow K+ route (`gb`, E_K -97 mV, `TAU_GB` 563 ms). Each spike adds
R dg = a, with no kernel change. At a = 0.01 at 20 mV, MN9 under sugar keeps its 55 Hz onset
and settles to 5 to 10 Hz by 600 ms, near the LGMD's 18 to 30% steady fraction
([methods and candidates](../olfaction/methods-and-candidates.md)). Below 20 mV the quiet state
is unstable: at 10 mV, a = 0.1 quenches a startup ignition and re-ignites as the
afterhyperpolarization decays. That is 1.1M spikes in 100 ms at rest, the optic lobe first, and
a 1.15M burst at 300 to 400 ms under sugar. Slow negative feedback turns ignition into
oscillation and does not remove it.

This repeats step 8's finding ([gain wall](../olfaction/gain-wall-experiments.md)), now on the
held-out assays: no global distance opens a window with MN9 in it.

## The gate under Shiu's model, MaleCNS

`gate --seeds 6`, his model with `reflexes.trials`' stimuli. The odour trial and the loom's GF
rows are not read. The loom drives the reference's LC4 and LPLC2 encoder rates.

| Row | Median | Seeds in bounds |
|---|---:|---:|
| `rest_net_hz` | 0.000 | 6/6 |
| `sugar_mn9` | 48.6 Hz | 6/6 |
| `sugar_net_hz` | 0.591 | 6/6 |
| `sugar_gf` | 0.000 | 6/6 |
| `bitter_margin` | 21.1 | 6/6 |
| `bitter_mn9` | 0.000 | 5/6 |
| `weak_mn9` | 2.73 | 5/6 |
| `dose_margin` | 41.9 | 6/6 |
| `loom_mn9` | 0.000 | 6/6 |
| `loom_net_hz` | 0.141 | 6/6 |
| `quiet_return_hz` | 0.705 | 0/6 |
| `quiet_mn9` | 0.000 | 6/6 |

His model holds `weak_mn9` and `quiet_mn9`, which the reference misses. Neither model holds
`quiet_return_hz`. `scorecard.gate` reads these verdicts from the contract's Comparison column.
At step 23's values the reference stands at or above his model on 10 of the 11 rows, all but
`quiet_mn9`. Step 23's tally of 15 of 22 counted no gate row, so the same values now count 25 of
33. The scorecard has not been rerun, since no identity changed.

## The attribution, as the step's first clause asks

Between Shiu's published 0.829 and the reference's 0.538:
- **Graph and mapping:** -0.082, all of it false positives (his model, his protocol).
- **Protocol:** +0.071, his 30-run pooling against the contract's one trial.
- **Kernel versus his code:** -0.12. KC-to-KC recurrence accounts for 0.02 and the rest is
  unattributed.
- **Named dynamics features:** the rest.
  - The 20 mV threshold silences the relays.
  - It is forced: the conductance form's weak inhibition at rest and the size rule each ignite
    the brain below about 18 mV, and ignition starts in the SEZ premotor network under sugar.
  - Signs cost diatom.

## Open

- **The repair.** Neither threshold, size power, inhibitory strength nor adaptation opens a
  window, alone or crossed. The candidates left change where excitability lives rather than
  how much: per-family operating points in the SEZ, graded optic-lobe cells, or a stimulus
  that is not 77 GRNs at 100 Hz. Each needs its own gate before a held-out read, since this
  ladder has already read the held-out set many times.
- **The criterion (hypothesis).** "Every `heldout.*` at or above Shiu's column" asks the
  reference to beat his own model on this graph. His model on MaleCNS reads 0.818 on the
  screen against 0.829 and 0.417 on required against 0.583. The matched comparison is his model
  on MaleCNS under the contract's protocol.
- **The missing tonic state.** The disinhibition rows above need a resting SEZ that fires. A
  joint solve should carry per-class resting drive, or it fits the other rows around a silence
  the data contradicts.
- **The reference on his graph** (v783 with mapped families) is not run.
