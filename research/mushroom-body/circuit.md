# Mushroom-body circuit and odor history

Reference for the 10a bounded circuit and historical whole-cell and compartment tests.
These tests used prescribed PN input and fixed effective connectivity.
They establish an operating regime, not a complete biological representation or a learning result.
[Graded APL controls](apl-controls.md) supersede the forced-spike light assays below.

## 10a: the circuit before the rule, the bars before the run

`kenyon.mushroom_body(c)`: the 4,505 KC, MBON, DAN, APL and DPM cells with their 11,652
presynaptic cells as a silent boundary supplying 22.5% of the circuit's input synapses; the
383 cholinergic uniglomerular PNs on it rest at Turner 2008's 4.6 Hz as terminals and follow
Olsen 2010's Eq 1 (Rmax 165, sigma 12, exponent 1.5) over DoOR's ORN rates under an odour,
the 500 ms valve of Turner's protocol; the other PNs, the 661 central-complex cells and the
10,494 unclassed inputs stay silent, the DANs with them in the frozen baseline. The bounded
rule's background protocols add `learning.TONIC`. The synapse file resolves the lobes, the peduncle and the calyx and no
compartment (`build_mb_synapses.py`: gL 1.13M, CA 0.51M, aL 0.38M, b'L 0.36M, bL 0.32M,
a'L 0.17M, PED 0.16M of the 3.92M synapses with an endpoint in the circuit), so 15c's APL
nodes are those seven plus one for the rest, and 10b's compartments come from the MBON
type (the DAN-to-MBON pairing checks: PAM08 and PAM07 onto MBON05 in gL, PAM06 onto MBON03
in b'L, PAM10 onto MBON06 in bL, PAM11 onto MBON07 in aL). 9a's calyx split by-product:
33,915 of the 1.15M KC-to-KC synapses sit in the calyx, 3%.
The original comparison used Li 2020's 12%, which describes a different denominator, the share of KC calyx input.

The withheld rows, committed before `python -m learn2fly.mushroom_body.kenyon --circuit --odours` runs, read over
0 to 2 s after odour onset (Turner's window) on the KCs of the circuit:

| row | bar | source |
|---|---|---|
| KCs recruited per odour, a spike in the window | 6 +- 5% | Turner 2008, 25 odours, n 71 KCs. The original equivalence to Chen's 3 s.d. calcium criterion was an unvalidated assumption. |
| population sparseness per odour | 0.94 +- 0.02 | Chen 2026 Fig 2D, normal sleep, n 18, on their S_p (Treves and Rolls, corrected for N) over spike counts |
| the similar pair's overlap, 4O:1M against 1O:4M, Fisher z | 0.52 +- 0.1 | Chen 2026 Fig 2E, normal sleep |
| the dissimilar pair's overlap, 4O:1M against PA | 0.42 +- 0.1 | Chen 2026 Fig 2F, normal sleep |
| similar above dissimilar | z(similar) > z(dissimilar) | Chen 2026 Fig 2C's matrix |

The odours' ORN rates come from DoOR's merged matrix (`door_response_matrix.csv`,
`data/hallem-2006/`) back-transformed to Hallem 2006's scale, since Hallem's own screen has
neither 3-octanol nor 4-methylcyclohexanol; DoOR covers 3-octanol on 40 of 52 receptors and
4-methylcyclohexanol on 19, a receptor it lacks reading 0, and a 4:1 mixture is the
proportion-weighted sum clipped at the scale's top, labelled as such.

Predictions: at the frozen gain a glomerulus at 150 Hz fires the KCs it reaches (the Fig 1D
row above), so an odour that drives ten glomeruli above 100 Hz recruits far more than 6% of
KCs, likely 20 to 40%, with sparseness under 0.8; the whole-cell APL at 120 MOhm, which
hyperpolarises every KC by 10 mV under its own 400 Hz drive, will not restore the fly's
sparseness, since its inhibition is uniform and late; the similar pair's overlap reads above
the dissimilar pair's, as the ORN vectors' overlap orders them, but both z values sit above
Chen's because the population is dense. 15c's compartments (`--compartments`) then enter
against the Inada rows the frozen model leaves (the class order, the offset, the unconnected
KCs) and are read on these rows beside them; the sleep-loss intervention waits on a pass.

### Results: the circuit with the whole-cell APL

`python -m learn2fly.mushroom_body.kenyon --circuit --odours`, seed 0, `data/kenyon-10a-circuit.log`, no run
censored; the probe `data/probe_10a_odour.py`.

| row | bar | read |
|---|---|---|
| KCs recruited per odour | 6 +- 5% | 0% under every odour and both mixtures |
| population sparseness | 0.94 | 1 (nan where no KC fires) |
| the pairs' overlap | z 0.52, 0.42, similar above dissimilar | nan, nan |

The measured model recruitment was zero rather than the predicted dense response.
The PNs fire as forced (7,198 spikes in the 500 ms odour against 7,469 expected), the
best-driven gamma KCs, 156 to 159 PN synapses from PNs above 100 Hz, peak at -29 to -33 mV
against their -8 mV threshold, and no KC of any class crosses. With APL silenced 42% of the
KCs fire (12,416 spikes over 2 s; a/b peaks -20, a'/b' -32, g -9 to -13 mV), just above the
predicted 20 to 40% range. APL rises from -50 to -32 mV, a graded factor near two per block.
The model's uniform APL feedback suppresses recruitment in this preparation.
This rescue identifies effective inhibition as a lever. It does not isolate locality from strength or loading.

The Inada rows on the circuit (one KC per Fig 4C run, the boundary silent, the uniglomerular
PNs at 4.6 Hz): single-glomerulus peak 24.6 mV (recorded 15), summation slope 0.61 (0.85;
a'/b' 0.67, a/b 0.66, g 0.70), the offset per KC's own spike 0.000 in every class (-0.2,
-1.1, -0.1: one KC's spikes move the whole-cell APL not at all), unconnected KCs inhibited
under Mz19 78% (about 50%, the row the full graph read at 0%: with the circuit's PNs at
their rest APL sits high enough to reach every KC), APL saturation -9.6 mV (a'/b' -15.0,
a/b -4.6, g -9.1 against -10 equal across classes), the PTX share 0.42 (0.61) and the
PTX-plus-CGP share -0.72 (0.26; every GABA weight gone, the KC depolarises under the light).

### Results: APL as compartments, 15c

`python -m learn2fly.mushroom_body.kenyon --compartments --odours`, seed 0, `data/kenyon-10a-compartments.log`: the
same circuit with each APL split into eight graded nodes, one per neuropil the synapse file
resolves and one for the rest, every contact kept, no other change.

| row | bar | whole-cell APL | APL as compartments |
|---|---|---|---|
| KCs recruited per odour, OCT, MCH, PA, 4O:1M, 1O:4M | 6 +- 5% | 0, 0, 0, 0, 0 | 5.4, 2.9, 7.1, 5.3, 4.6% |
| population sparseness | 0.94 +- 0.02 | 1 | 0.976, 0.988, 0.967, 0.976, 0.980 |
| the similar pair's overlap, z | 0.52 +- 0.1 | nan | 1.40 |
| the dissimilar pair's overlap, z | 0.42 +- 0.1 | nan | 0.59 |
| similar above dissimilar | yes | no read | yes |
| offset per own spike, a/b, a'/b', g | -0.2, -1.1, -0.1 | 0, 0, 0 | -0.006, -0.001, 0 |
| unconnected KCs inhibited under Mz19 | about 50% | 78% | 13% |
| APL saturation, all | -10 | -9.6 | -9.6 |
| single-glomerulus peak, summation slope | 15, 0.85 | 24.6, 0.61 | 31.2, 0.71 |

The compartments recruit KCs inside Turner's bar, but also multiply APL's aggregate leak
conductance and capacitance eightfold. A whole cell at 15 MOhm supplies the loading control
for eight nodes at 120 MOhm. Recruitment alone cannot identify locality. Similar-odour
overlap remains far above Chen's value, so the recruitment result is not a representation
pass. The direct APL saturation columns above used forced spikes and are superseded by
[step 1's graded-conductance assay](apl-controls.md#step-1-graded-apl-and-the-loading-control).

The offset and unconnected rows remain separate constraints. Spatial recruitment could
explain which KCs are inhibited. Passive coupling among 20 ms nodes supplies no intrinsic
500 ms persistence. Step 6 separates strength, locality at matched loading, and slow
inhibition before another mechanism is adopted.


## Boundary census and synapse provenance

The design census used `data/probe_plan_mb.py`: KC 4,064, MBON 97, DAN 340, APL 2, DPM 2, total 4,505.
PNs contribute 401,641 input synapses, 390,928 onto KCs.
Unclassed central inputs contribute 401,112 contacts onto DANs and MBONs.
PAM08 has 50 cells in the design census. PAM08 and PAM07 were candidates for controlled gamma-4 stimulation.
Direct DAN-to-MBON contacts check compartment identity. They do not quantify volume transmission onto KC synapses.
The selected gamma-only output candidates are MBON05, MBON21, and MBON29.

`build_mb_synapses.py` streams the 2.97 GB traced-only synapse feather.
The graph release and source inventory are in [connectome data](../data/connectomes.md).
The output holds every contact with an endpoint in the mushroom body as
`pre, post, neuropil, x_post, y_post, z_post, compartment`.
`primary_post` resolves lobes, calyx, and peduncle, not the finer DAN-MBON compartments.
`ROWS` and `NEUROPILS` checks fail on census or unresolved-name drift.
The builder also prints the KC-to-KC calyx split, KC-APL counts by neuropil, and DAN-to-MBON pairing.

## Compartments from the dopaminergic tiling

A synapse in a tiled neuropil takes the compartment of the nearest DAN-to-KC synapse of that
neuropil's tiling types within 5 um, through `scipy.spatial.cKDTree` over the postsynaptic
coordinates at 8 nm per voxel, one tree per neuropil (`build_mb_synapses.COMPARTMENT_DANS`).
In the gamma lobe PAM08 and PAM07 give gamma4, PAM01 gamma5, PAM12 gamma3, PPL103 gamma2
and PPL101 gamma1, from 90,069 reference synapses; in the peduncle PPL101 gives `pedc` from
2,817; in the alpha lobe PAM11 gives `a1`, PPL105 `a2` and PPL106 `a3` from 16,797. The
builder verifies each entry by the DAN type's top MBON in that neuropil: MBON05 under PAM08
and PAM07, MBON01 under PAM01, MBON09 under PAM12, MBON32 under PPL103, MBON11 under
PPL101 in both gL and PED, MBON07 under PAM11, MBON18 under PPL105 and MBON14 under
PPL106 (`data/build-mb-synapses.log`). The two gamma lobes together span 234 by 56 by
79 um, and 29,347 of their 1.13M synapses have no reference within 5 um; the peduncle's
sparse PPL101 references leave 58,165 of its 164,360 synapses unlabelled, the alpha lobe
801 of 384,208. The gamma labels are unchanged by the two added neuropils. The 8 nm voxel is
confirmed against anatomy: the two APL cells' synapse centroids lie 136 um apart, the
separation of the two mushroom bodies, and the seven mushroom-body neuropils together span
236 by 128 by 198 um.

The method reproduces each output's declared compartment span but misses the 95% bar
committed for MBON05 before the run.

| Cell | Type span | gL share of its KC synapses | gamma4 share of the gL ones |
|---|---|---:|---:|
| MBON05, cell 14675, soma L | gamma4 dendrite, gamma1gamma2 axon | 81.3% | 87.5% |
| MBON05, cell 146, soma R | the same | 98.0% | 90.2% |
| MBON21, cells 15091 and 257 | gamma4 and gamma5 | 74.7% and 96.1% | 81.6% and 74.3% |
| MBON29, cells 15115 and 14700 | gamma4 and gamma5 | 80.0% and 91.8% | 60.3% and 51.4% |

MBON21 and MBON29 are gamma4gamma5 cells by type, and the rule puts a real share of their
input in gamma5, which supports it. MBON05's shortfall has two parts that the 95% bar did
not separate. On cell 14675 the gamma1gamma2 axon collects 1,048 Kenyon-cell synapses, 7.5%
of its gamma-lobe contacts, which are real and cannot land in gamma4. Adjacent-compartment
confusion at the gamma3 and gamma5 borders accounts for a further 5.0%. Of the contacts in
the three dendritic compartments, 94.6% land in gamma4 on both MBON05 cells, still under
the bar. A majority vote over the 5, 15, and 31 nearest references moves that to at most
96.3% and never lifts the all-gamma-lobe share above 91.3%, so no neighbour count clears
the bar as written (`data/probe_compartment_k.py`, `data/probe-compartment-k.log`). The
vote is not adopted: tuning the neighbour count to clear a bar is a rebaseline.

The gL fallback remains the historical circuit calibration. Step 3 adds a separate CRE tree,
PAM08/PAM07 for gamma4 and PAM01 for gamma5, while every gL label reproduces bit for bit.
The selected MBON05 has 12,213 gamma4 contacts in gL and 2,783 in CRE, or 87.2875% of
all 17,180 KC contacts. Its gamma5 share is 589 / 17,180, or 3.4284%, including 123 in CRE.
MBON21's whole-cell gamma4/gamma5 shares are 74.949%/18.442% on the selected output;
MBON29's are 57.658%/39.522%. The 5 um nearest-reference rule remains an anatomical assumption.
MBON11 retains 2,438 unlabelled central-brain contacts without a DAN reference.
`conditioning.Circuit.plastic` carries the gL count and each compartment count per edge.
Each labelled compartment now has an independent bounded strength, mixed linearly with
unlabelled contacts at one. [Bounded rule](../learning/bounded-rule.md) records the refit.

## Implementation and observation semantics

`operating.bounded` retains presynaptic cells outside the circuit as boundary terminals.
`kenyon.uniglomerular` selects cholinergic PN types whose first name component matches a graph ORN glomerulus.
`mushroom_body` writes their `spontaneous_hz` to `PN_REST_HZ` and other boundary rates to zero.
The fixed circuit retains MBON-to-DAN feedback, DPM, and DAN cells.
Silent-background trials retain Handler's explant condition. Hige recorded in vivo, so his
rows on the silent background omit tonic activity his preparation had. The background, S4,
and launch experiments use `learning.TONIC`, with its rate-transfer assumptions recorded beside them.

`door_rates` joins odor names to InChIKey using per-receptor `Or*.csv` files.
`door_response_matrix.csv` has InChIKey rows. `door_mappings.csv` maps receptors to glomeruli.
Hallem.2006.EN's range is -24 to 294 spikes/s, from `door_response_range.csv`.
`door_rates` clips negative transformed rates to zero and fills missing receptor responses with zero.
The latter is a missing-data assumption, not measured sensory silence.
`pn_rate` applies the stated Olsen saturating transform without lateral input.
`odour_stimulus` replaces PN background over `ODOUR_MS=500` ms.
`population` counts spikes for 2,000 ms after onset and returns recruitment, sparseness, and counts.
The Treves-Rolls value is `(1-mean(r)^2/mean(r^2))/(1-1/N)`.
An all-zero vector gives undefined sparseness in the current implementation.
`overlap` computes Pearson r across KC count vectors and transforms it with atanh.

`apl_compartments(sub,c)` places contacts in `CA,PED,aL,a'L,bL,b'L,gL` and one remainder node.
Both directions are preserved. The nodes keep type APL and read `R_IN` and `GRADED`.
The original cells remain contactless as `APL_whole`.
Each new node currently inherits 120 MOhm and the whole-cell membrane constant.
Independent nodes are a coarse modeling assumption. Amin's local activity does not establish those exact boundaries.

## Superseded observation assumptions

The original bar table equated a spike in a silent population with Chen's calcium threshold.
That equivalence is unproven. Calcium, spike count, and prescribed PN rate are distinct observables.
The original compartment rescue changed locality and aggregate electrical loading together.
The loading control and comparable-population requirements are recorded in [APL controls](apl-controls.md).
