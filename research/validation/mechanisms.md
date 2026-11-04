# Candidate missing mechanisms

These are the mechanisms the reference most likely lacks, given step 24's failures
([matched arms](matched-arms.md)) and [the solver](solver.md)'s readings. Claude and Astra agreed
the ranking on 2026-11-03 after an adversarial exchange. Each is a hypothesis with a test, not a
result.

## The ranking

| # | Mechanism | Rows it could explain | Evidence | Against it |
|---|---|---|---|---|
| 1 | Tonic excitation balanced by active inhibition in the feeding circuit: premotor cells excited but held back | phantom and tentacular directly, marge conditionally. Possibly `weak_mn9` and the 7 routed positives, if relays sit nearer threshold; that coverage is a prediction | Phantom → Scapula (GNG087, glutamate) → Roundup → MN9 at 267, 251 and 381 synapses in MaleCNS. At the reference's rest Scapula and Roundup fire 0 Hz, and none of Roundup's 295 excitatory inputs (6,235 synapses) fire. Shiu 2024 proposes this chain and names "basal inhibition" absent from a zero-rate model. Pool 2014's four GABAergic DSOG1 neurons restrain feeding upstream of motor neurons | Raising central drive already breaks the quiet return, so this needs balance, not depolarization. The source of the tonic excitation is unknown |
| 2 | Fast activity-dependent depression of recurrent excitation | The stability window: positives silent at 20 mV, ignition below about 18 mV under sugar | Ignition is stimulus-driven, sustained and recurrent, in the SEZ premotor network. Slow per-cell adaptation oscillates, and stronger inhibition stabilizes without separating positives from negatives. Kazama and Wilson 2008 show depression amplifying weak over strong input at ORN to PN | Precedent only, at another synapse. Step 8's blanket depression was a partial rescue with excess antennal-lobe activity and no clean return. It also weakens the forced positives' own output |
| 3 | Receptor-specific serotonergic and peptidergic signalling | diatom (serotonergic, its spikes reach no membrane here) and usnea | Shiu 2024: knocking down Amontillado, the prohormone convertase, phenocopies Usnea silencing | "Neuromodulation" explains anything unless source, target, sign and timescale are stated. A global serotonin sign would be another unsupported rule |

Ranked lower, with reasons:
- **Glutamate's sign:** it excites at some fly synapses. Read as excitatory, marge would have
  4,167 two-hop excitatory synapse products onto MN9, near clavicle's 3,913, but that is one row.
- **Graded transmission in SEZ local interneurons.**
- **Synapse placement against the point-neuron size rule.**
- **Gap junctions.**
- **Spiking photoreceptors overdriving the optic lobe:** this fits the optic lobe's bistability
  at rest, not the SEZ.
- **Membrane noise:** the relays sit 14 to 19 mV under threshold, so noise is no rescue.

**JO-F to aBN1** (29 Hz, where the fly does not respond) is in none of the three. Two checks come
first, its label kept fixed meanwhile:
- the decision rule: Shiu's model gives 1.23 Hz, which the any-spike rule calls a response;
- the 150 Hz JO drive and aBN1's effective gain under the size rule.

Missing inhibition or wrong transmission are not excluded.

## The tests, in order

1. **Graded diagnostics in the solver.** These are search signals only. They never change what
   satisfies a measurement and never offset ignition or a failed row.
   - A silent "should fire" call is graded along its chain (for test 1: Scapula's suppression,
     Roundup's threshold margin and firing, then MN9).
   - Each is graded by a sustained or high-percentile margin against its matched resting
     baseline, not a single peak.
   - False positives add a spike-count penalty.
2. **Tonic gating, the minimal causal version.** Tonic excitation into Roundup's pathway and an
   active Scapula, driven through its membrane so it stays suppressible. The signature that
   establishes sufficiency in the model:
   - at rest, Roundup and MN9 stay quiet;
   - activating Phantom suppresses Scapula and releases Roundup, then MN9;
   - silencing Scapula directly reproduces the release;
   - removing the tonic excitation abolishes it.

   GNG095 and GNG088 enter only after that. A pass leaves the fly's source and magnitude of the
   tonic excitation open. Extending the hypothesis to the 7 routed positives waits on the result.
3. **Depression against static weakening.** Cross a small threshold bracket with depression on
   anatomically defined SEZ recurrent excitatory populations, beside a static weakening of the
   same synapses by depression's steady factor. Read rest, weak and full sugar, roundup, one
   silent positive, one strong false positive and the return.
   - A pass keeps early transmission, cuts sustained recurrence and separates positives from
     negatives better than the static control.
   - Lower activity alone is attenuation, not a solution.
   - A failure rejects that placement and kinetic range, not depression.
4. **Receptor-specific signalling.** First resolve the transmitter, peptide and receptor evidence
   for diatom, usnea and their targets. Then compare a source-dependent receptor effect against a
   matched constant drive, with the source silenced. A rescue that constant drive also gives does
   not establish the signalling.

## Results so far

Solver reads on three seeds. Logs are in `data/solver/`.

- **Test 1, gating** (`gating-grid.log`, `gating-inhibition.log`): fails at two links.
  - Scapula's 251 synapses hold a tonically driven Roundup only at 4 to 6.5 times the
    inhibitory contact.
  - A Roundup pacing at 61 Hz leaves MN9 3 to 6 mV under threshold.
- **Timing control** (`localize.log`): at one model point, a natural Roundup at 44.7 Hz (interval
  CV 0.24) and a forced Poisson one at 43.7 Hz (CV 0.88) give MN9 the same mean R ge, 0.305
  against 0.312. Only the irregular train fires it, at 3.3 Hz. MN9 integrates fluctuations, so
  tonic excitation should enter as fluctuating synaptic input, not a DC drive. Forced trains
  also reach 0.1 ms intervals, as Shiu's refractory-0 targets do.
- **Localization** (`localize.log`): G2N_1 stalls at its first relays. Its 57 to 72 synapses give
  R ge 0.05 to 0.11 on relays of 4,000 to 6,900 inputs: about 10 mV a volley against 20, where
  Shiu's 0.275 mV contacts give about 16 against 7. Kitty reaches MN9 through GNG120, at 364 and
  285 synapses then 360 onto MN9. Shiu's published model calls kitty a response too.
- **The coupled test** (`grid-threshold-depression.log`): MN9's excitatory premotor threshold
  −4 mV with depression 0.2 on the cholinergic SEZ senders reaches loss 2.703 and 113 rows.
  - That is screen 0.710 (6 of 13 positives, G2N_1 among them; kitty and trumpet false), with
    `weak_mn9` holding.
  - Neither change alone helps. The threshold alone ignites under held-out conditions. Depression
    alone silences MN9 under sugar.
- **The static-weakening control** (`static-control.log`): fixed factors of 0.9 to 0.5 on the same
  senders transmit the positives as well or better (7 to 8 at 0.8 to 0.9), but MN9 keeps
  firing after sugar ends (`quiet_mn9`, loss 28 to 132). Depression's depletion is what ends the
  reverberation, so mechanism 2 passes its control.

## The antennal lobe, split off

`read_olfaction` reads rest and the odour trial in 0.5 s. With Bhandawat's fixed early epoch, DL1,
DM2 and DM4 PNs fire 0 Hz under ethyl butyrate at the best feeding model. Their ORNs run at
Hallem's rates (`lobe-localize.log`). No grid of PN threshold, PN gain, PN inhibitory reversal,
LN drive or ORN depression moves them (`lobe-grid.log`, `lobe-grid-2.log`).

**Localization** (`lobe-factorial.log`). The three fail focally too, with only their own ORNs
driven, so the lateral explanation alone is insufficient.

**Inputs from outside the lobe** (`lobe-compartment.log`). Of the PNs' 1.3M input synapses, 195,419
come from outside the lobe: lateral-horn LHPD, LHPV, LHAV and LHCENT, APL, MB-C1 and CB types.
- **Rest:** cutting those inputs drops the PN rest from 2.12 to 0 and the LN rest to 0.06 Hz. The
  rest rows held on axonal drive.
- **LN inhibition:** cutting LN inhibition as well lifts DM2 to 62, DM3 to 173, DM4 to 51 and VM2 to
  110 Hz.
- **Feedforward:** DL1 still reaches only 2 Hz from 40 Hz of its own ORN input.

Three faults remain:
- a point neuron that sums axonal inputs at its soma;
- LN inhibition that dominates the early epoch;
- an ORN synapse whose resource rests near 11% under its 10.7 Hz spontaneous rate.

**Matched observations** (`learn2fly.build.build_bhandawat_psth`, `data/build-bhandawat-psth.log`).
Bhandawat's Supplementary Figure 2 is vector artwork. The builder reads all 280 PSTHs (7 glomeruli,
20 odours, ORN and PN, mean and SEM) from the PDF's own paths. Inverted SEM bounds affect 0.9% of
points, single onset points. Under ethyl butyrate, early epoch:

| Glomerulus | ORN Hz | PN Hz | Hallem ORN Hz |
|---|---:|---:|---:|
| DL1 | 16.7 | 91.4 | 43 |
| DM3 | 15.8 | 156.3 | 75 |
| DM4 | 50.3 | 120.3 | 41 |
| DM2 | 227.0 | 154.7 | 197 |
| VM2 | 211.7 | 120.9 | 201 |

DL1 and DM3 PNs fire 91 and 156 Hz while their own ORNs sit near their spontaneous rate. That is
lateral input, which the model lacks: the eLN-to-PN electrical route is zeroed in `lif.ROUTES`.

The matched rows (`solver.matched_rows`) feed his ORN PSTHs into the seven recorded types, with
Hallem's rates elsewhere. At the best feeding model every one fails: the PNs fire 0 to 80 Hz
against bands from 68 to 187 Hz.

**The lateral path, localized** (`lobe-matched.log`, `eln-localize.log`, `eln-recurrence.log`,
`eln-other.log`). On the matched history the full pattern lowers every PN against its focal response.
The 30 lLN1_bc cells, candidate eLNs, fire 10.8 Hz under the odour. Their largest input, the
eLN-to-eLN block, is zeroed in `lif.ROUTES`, and so is their output to PNs.

| Restored block | 0.05 | 0.2 | 1 |
|---|---|---|---|
| lLN1_bc → lLN1_bc | 16.3 Hz, reversible | uncensored but locally persistent: rest 63, return 226 Hz | 98 at rest |
| other eLNs → lLN1_bc | 11.9 Hz | 17.7 Hz | 27 Hz, early epoch −47.3 mV against −48.3 |

Neither yields the odour-dependent source depolarization an eLN-to-PN electrical term would need.
The coupling term (a kernel change) waits. The feedforward synapse refit comes first: in the clean
test PN output tracks the ORN synapse's state.

**The ORN synapse refit** (`learn2fly.olfaction.joint`; `data/synapse-joint.log`, `-2.log` and
`-3.log`). One objective holds every VM2 protocol, each counted once, with residuals per protocol.
The arms are K, S1, F1 (depletion times a second factor, S5's form), F1s (slow component freed)
and F1c (F1 with step 11's activity-sped recovery).
1. **Free amplitude:** every arm inflates the rested event to 26 to 50 pA.
2. **Soft penalty toward the two example cells' 8.6 to 15.9 pA:** every arm exceeds it and still
   misses.
3. **Recording groups, Fig 9B's four currents sharing one profiled scale:** that group implies
   rested events of 28 to 67 pA. Even so, every arm keeps the shape residuals:
   - it underestimates the 20 and 50 Hz currents;
   - none falls above 50 Hz;
   - all miss the charge, Fig 8F at 50 Hz and the curare share.

Scale mismatch between example cells and the averaged group is real but does not explain the
conflict. Next, by the agreed rule, is a recruited charge-carrying component. It is held to the
within-panel buildup, ripple, frequency dependence and offset tail, with the isolated-event
waveform preserved, not to the 4.5 pA level alone.
