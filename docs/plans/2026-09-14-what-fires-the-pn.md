# What fires the PN (step 3)

Research: `to-do.md` 3 and finding 11, `research/inhibition-by-receptor.md` "Step 2",
`research/2026-09-14-project-review.md` item 3, Kazama and Wilson 2008 Fig 2C, 5C, 8D to 8F,
Gouwens and Wilson 2009 Fig 4A, 6, 7, 8 and Table 1 with their NEURON model (ModelDB 118662,
`data/papers/gouwens-wilson-2009/modeldb/`, cell 3 on morphology 2).

## Goal

Name what makes a resting PN fire 1 to 5 Hz where step 2's point neuron sits 17 mV under
threshold at the recorded fluctuation. Two mechanisms enter against one re-pinned baseline.
Each is scored on the rows it can move. The verdict may be neither.

## Decisions

- **Baseline first.** The ORN synapse's fast resource is re-pinned on Kazama's own prep.
  `operating.kazama_synapse` solves (release, tau_rec) by least squares on two rows, each
  weighted by its bar: DM4's evoked uEPSC at 4 Hz over the rested one (10.7 over 41.0) and
  VM2's tenth test EPSC over the first at 20 Hz after 7 Hz (0.35 +- 0.1, `TRAIN_TENTH`).
  Nagel's slow resource stays. The recorded release probability 0.79 (Fig 5C), the 7 Hz
  steady state and the 15 Hz eighth print beside the pin as checks, never fitted.
  `lif.ORN_SYNAPSE["K"]` holds the pin, `DEPRESSION`'s ORN row reads it, `ORN_PN_GAIN` is
  re-derived under it, and `python operating.py --pins` exits nonzero when either drifts.
- **The selection input is step 2's probe.** `kazama.resting` records the DM4 PN's four
  conductances under the prep. `pn.py` integrates both mechanisms offline from that trace:
  the point LIF reproduces the kernel's voltage (the check), then the mechanism's single-cell
  dynamics replace it. The kernel is built for a mechanism only after the mechanism has earned
  it on the rows below.
- **A, the exponential term.** An EIF term `Delta_T exp((v - v_T) / Delta_T)` on the PN with
  `v_T` the recorded threshold. `Delta_T` is the one constant, pinned so the term's resting
  current equals Gouwens Fig 8's rest shift: the TTX-sensitive share, 1.9 to 5.1 mV, as the
  pin, the whole 10 mV as the labelled upper bound. The closed form fixes the separatrix
  before the probe runs. The probe gives the rate row.
- **B, the cable.** `pn.py` rebuilds Gouwens' passive model in numpy from the published
  morphology (R_m 20.8, C_m 0.79, R_i 266.1, cell 3), with the SIZ at the start of the axon
  distal to the bifurcation and the unitary synapse on 25 tuft branches at the family's
  kinetics (`TAU_S`, `GS`), scaled to the somatic 6.19 mV. The cable is scored first on step
  2's frame rows: the somatic input resistance and the point-equivalent resistance's ratio to
  it (2.1 to 2.6 recorded), the somatic uEPSP half-width (26 ms), the somatic clamp charge
  over peak (18.8 ms), the peaks. Then the smallest reduction that reproduces those reads,
  a dendrite, a hub with the threshold and a soma as the observation, with the tuft's area
  and trunk scaled by the cell's input synapses and the hub and soma fixed, predicts Fig S2's
  four somatic resistances and the rate row from the probe. Adoption into the kernel requires
  the frame rows and the rate row on the probe. The lobe alone at PN median 1 to 5 Hz and LN
  2.3 to 4.6 without a controller is then the run.
- **The threshold is observed, not moved.** Gouwens Fig 7C's f-V curves are digitized as
  column reads and put beside the point neuron's rate under a somatic holding current. The
  recorded threshold stays the class's; the f-V is a row.
- **Neither is a result.** The verdict goes in the note either way. The reserved Olsen and
  Wilson 2008 Fig 1d condition (`build_lateral.py`) opens only for an adopted mechanism, its
  prediction committed first. With none adopted it stays reserved.
- **Every constant has a recording.** No per-glomerulus constant. The class row scales by the
  R x N rule's anatomy. A mismatch stays a row.

## Shape

| Home | Responsibility |
|---|---|
| `lif.py` | `ORN_SYNAPSE["K"]`, the ORN row of `DEPRESSION`, `ORN_PN_GAIN` re-pinned; `COMPARTMENTS` and the rule fields only if B is adopted |
| `operating.py` | `kazama_synapse(c)`, the two-row solve; `print_pins` gating both pins; `RESTING_DEPRESSION` from DM4's own rows |
| `pn.py` | Gouwens' cable from the hoc morphology, its reads, the reduction, A's closed form, both mechanisms on the probe, the frame-row and rate-row table |
| `kazama.py` | the table rerun at the baseline; the probe handed to `pn.py` |
| `tests/` | the solve's rows, the cable's invariants (area, somatic resistance, attenuation), the offline LIF against the kernel's probe |
| `research/inhibition-by-receptor.md` "Step 3" | predictions before the runs, then the tables and the verdict |

## Success criteria

- `to-do.md` 3 is the contract. The note carries predictions for the baseline table, A's
  separatrix and rate, and B's frame rows and rate before the runs.
- `python operating.py --pins` exits zero on the re-pinned synapse. `python kazama.py` and
  `python operating.py` are rerun at the baseline with the rows recorded.
- `python pn.py` prints the cable's reads against Gouwens' own figures (somatic resistance,
  Fig 4A attenuation, Fig 6's dendritic and somatic peaks, the 1.5 pA mEPSC), B's frame-row
  table, A's closed form, and both mechanisms' rate on the probe.
- The verdict names what is adopted, what is not, and why, on the development rows, with
  step 2's constraints preserved. If a mechanism is adopted: kernel parity tests green, the
  lobe alone run, the Olsen condition predicted then digitized.
- `ruff check .` and `python -m pytest tests` are green. The gate and `physiology.py` are
  rerun on the frozen model. The transform's verdict is recorded.

## Banned shortcuts

No constant read off a Kazama row it is scored on. No per-glomerulus resistance. No
threshold moved by hand: the SIZ's threshold is the recorded somatic one through the cable's
attenuation. The probe's conductance trace is the baseline's, never re-drawn per mechanism.
