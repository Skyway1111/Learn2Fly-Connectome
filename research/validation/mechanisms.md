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
