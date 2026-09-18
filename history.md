# Research history

Completed steps and what each established. The open steps are in [to-do.md](to-do.md); a
step moves here once its topic record holds its outcome.

## Steps 1 to 12

A checkbox stood for four claims at once. Each completed step records them apart, and an
informative failed experiment stays complete as an investigation. The text each step stood on,
its pre-declared branches and its outcome as written, is
[the roadmap at 85ce80c](research/validation/roadmap-2026-09-17-steps-1-12.md).

| Step | Investigation | Biological criterion | In the reference model | Transferred | Record |
|---|---|---|---|---|---|
| 1 Learning circuit | executed | met: a linear charge readout, trial CV 0.011, paired equals unpaired at efficacy 1 | `conditioning.FROZEN` | not tested; the KC-to-MBON unitary is unpinned and MBON05 never spikes | [circuit baseline](research/learning/circuit-baseline.md) |
| 2 Timing rule | executed | met on Handler's held-out timing bounds and five receptor signs; unbounded | superseded by 3 and 4 | Hige's forward LTD and CS- transferred, his backward null did not | [timing rule](research/learning/timing-rule.md) |
| 3 Bounded write, resting point | executed | 67 of 73: a learned change relaxes within minutes and every read under tonic activity writes | the bounded form, `Rule` | no | [bounded rule](research/learning/bounded-rule.md) |
| 4 Tonic against phasic dopamine | executed, audited | no candidate holds every row; (b) holds Handler and misses Hige forward at 35%, the one-pulse CS- and S4 | `RULE` `dfacca024c1686ca` | the gamma1pedc transfer fails | [tonic writing](research/learning/tonic-writing.md), [audit](research/learning/transduction-audit.md) |
| 5 Interference, selective writing | executed | 69 of 69 on silence; weak activity writes 46 to 1 over the cue at 2 Hz | the share law, a silent-background law | the constant gate is a gain rescale; the voltage form is undecidable on a commanded cue | [interference](research/learning/interference.md) |
| 6 Representation fidelity | executed | unmet: similar-odour z 0.916 against Chen's 0.52, inherited from the PN rates | `lif.E_I_FAMILY` -78.4 mV for KCs | no: "similar" is concentration-dependent on this input | [odour representation](research/mushroom-body/odour-representation.md), [KC reversal](research/mushroom-body/kc-reversal.md) |
| 7 Retention, gate, bank | executed | unmet: the rest holds while a contrast contracts 1.2% a read and 25% a pairing; the gate loses the read at rest; an independent bank averages its columns | nothing adopted; `WEAK_HZ` 0.5 sourced | no | [retention](research/learning/retention.md), [gate](research/learning/gate.md), [bank](research/learning/bank.md) |
| 8 Teaching loop | executed | unmet: no output spikes at the frozen strengths, the gamma-4 loop is inhibitory against Cohn's sign, the locust-pinned level runs it backwards | MBON05's reversal as its family row | no | [teaching loop](research/learning/teaching-loop.md) |
| 9 Persistence, forgetting, recovery | executed; contracts repaired in step 0 | unmet: no write without a KC spike, no store a read does not erase; the DopR1 arm and the DopR2 baseline fail structurally | nothing adopted | Berry's three signs and the DopR2 plasticity ratios hold with no refit | [induction](research/learning/induction.md), [persistence](research/learning/persistence.md) |
| 10 PN measurement | executed | unmet: every generator fires 0 Hz at the assumed SIZ threshold and none reaches Gouwens' f-V | not a kernel row | the unfitted star tracks the cable at r 0.9998 | [PN measurement](research/olfaction/pn-measurement.md) |
| 11 ORN transmission | executed | unmet whole: K is DM4's synapse, no form holds above 20 Hz, DM1's tonic drive is 5 to 8 times the fly's | `lif` keeps K | no | [ORN transmission](research/olfaction/orn-transmission.md), [dose model](research/olfaction/dose-model.md) |
| 12 Antennal lobe, odour entry | executed | unmet whole: DM1 rests right under three inhibitory routes and nothing less; no configuration holds the rates with it | the pinned leak is a proposal; Inada's KC frame a candidate | no | [antennal lobe](research/olfaction/antennal-lobe.md), [odour pathway](research/mushroom-body/odour-pathway.md) |

What the working rule can claim after them: it writes locally among cued cells and
non-specifically across weakly active ones at the sourced 0.5 Hz; a cue-only read holds the rest
and contracts a learned contrast 1.2%, one new pairing 25%, so interference and not decay is the
loss; the gamma-4 teaching loop is inhibitory and open at the frozen strengths; and its only
memory is one strength per pair, which every read writes and no reminder restores. At Inada's own
frame the odour bank recruits 5.60% of KCs and the two cues reach 1,323 and 994 of MBON05's
gamma-4 synapses at a shared share of 0.6066: an unfitted entry condition for odour-driven
learning, not yet adopted or tested in a learning row.

## Step 0. Repair the experimental contracts. Complete, 2026-09-17

Recorded in the [review record](research/validation/research-review-2026-09-17.md) and
[persistence](research/learning/persistence.md), bundle `persistence-contracts`. Both P0 findings
held on the code. `persistence.postsynaptic_block` scored a dopamine-only write against Pribbenow
Fig 3h's acetylcholine-and-dopamine rise, a test a wrong mechanism could pass; the row is now
unsupported and each of the six interventions names the operation it needs, 2 of 6 expressible.
`persistence.history` delivered every cue at `RECORD`'s 1 s, so the recovery row compared 1 s
reminders with Yang's 1 min protocol; a history now declares its geometries and the recorded
diagnostic runs beside Yang's durations, both reduced. The recorded arm reproduces its record,
0.00312 to 0.00235 of acquisition. At Yang's durations the training nets potentiation under this
rule, -0.629 of the resting strength, and the 1 min reminders contract the contrast from 0.00327
to 0.00021 on every draw. Every unchanged block reproduces the archived log to the digit. The
cascade is sized on three accounts and holds one variable per unit at the rule's independent
adaptive state. Every bundle's small files are archived beside its manifest.
