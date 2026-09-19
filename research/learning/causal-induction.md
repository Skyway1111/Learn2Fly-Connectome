# Step 9R's induction: M1, the causal transduction

Roadmap 9R's first half. Every number is a model result from
`python -m learn2fly.learning.selection` unless labelled. Evidence: `data/selection-9r-m1.log`,
the grid on the one-KC instrument, 381 s, exit 1, 25 of 54 bounds, code `2fd36fff9564070c`;
`data/selection-9r-module.log`, the voltage row; `data/selection-9r-stream.log`, the network;
bundle `induction-9r`. The plan is [2026-09-18-model-selection](../../docs/plans/2026-09-18-model-selection.md).
The rule form is `learn2fly/learning/causal.py`, reached through a rule dict's `form` key, and
`learn2fly/core/cuda/causal.cuh` runs it in the kernel within 1e-9 of that loop. Step 9's [induction](induction.md) and [persistence](persistence.md) records stand.

## The verdict

**The roadmap's second branch. No M1 predicts Handler's DopR1 rows without a refit, and the one
admitted variant holds M0's rows and no more.** Eighteen variants were declared before any was
read: three dopamine scales across the sensor bracket, three calcium sensors, two depression
forms. Nine refuse Fig 6E's pins structurally, eight lose a development row, and one holds all
four. That variant sits at the bracket's linear end, where Gs reads nearly linearly and DAMB's Gq
is half-saturated at the pulse. It holds 21 of 32 held-out rows, as M0 does, and 2 of Handler's 6
DopR1 rows.

- **The cAMP level cannot drive depression.** Every level-form variant is refused at the pins,
  since the dopamine-alone cAMP of the -1.2 s pairing outlasts its lead (the table below).
  Depression reads the coincident production, `G_s E(k)`, the reduced equivalent the roadmap
  admits, and the cAMP level is its observable.
- **Receptor saturation moves the rest, not the DopR2 baseline.** Where dopamine saturates Gq
  at the pulse, the refit raises `eta_e` 4.5 to 21 times, the rest climbs to 6.7 to 7.9 of
  `W_MAX` 8, and the off-target write grows 5 to 115 times. The DopR2 baseline keeps under 0.04
  of wild type in every variant without the order-3 sensor, since any hyperbolic read is linear at
  the tonic level.
- **The calcium sensor rejects single spikes and costs the read at rest.** At order 3 the DopR2
  arm keeps 0.32 and 0.47 of wild type's baseline at the linear and middle scales, and at the
  linear scale the off-target write falls to 0.23 of the cued cell against M0's 0.30. A read at
  rest then moves the strength 0.026 against the trial CV 0.0155.
- **mAChR-B's measured voltage dependence cannot select on the circuit's own depolarization**
  (the voltage row below), so the constant and voltage arms were rejected at module level.
- **On the network the selected M1 is a worse learner than M0 at matched acquisition.** It writes
  1.36 times M0's share into the weak responders, and discrimination falls from 0.099 to 0.056.

## The candidate

| Part | M1 | Operation it serves |
|---|---|---|
| Receptor reads | `r = sD / (sD + EC50)`, Himmelreich's dDA1-Gs 0.61 uM, DAMB-Gs 7.37 uM, DAMB-Gq 56.7 nM | a dose per coupling |
| The scale `s` | GRAB-DA1m's 130 nM over the admissible half-saturation, 0.05 to 10 pulse units: 2.6, 0.184 and 0.013 uM per unit, never fitted | the sensor bracket, carried |
| Coupling | `G_s = r_1s + 0.5 r_2s`, `G_q = r_2q` | DAMB's cAMP half dDA1's |
| Arms | DopR1 null `r_1s = 0`; DopR2 null `r_2s = r_2q = 0`; Gq inhibited `G_q = 0` | receptor against coupling |
| KC eligibility | the calcium trace `k`, and `E(k) = k k^m / (3^m + k^m)` at order `m` 1 or 3 | rejects one or two spikes |
| cAMP | `dA/dt = G_s (E(k) + beta) - A / tau_a` | Rutabaga and the basal drive |
| Depression | `eta_a A E(k)`, the level form, or `eta_a G_s E(k)`, its reduced equivalent | causal cAMP |
| Potentiation | a KC spike releases `I S(k+)` from the `G_q` cascade and writes `eta_e` times it | causal ER release |

`tests/test_causal.py` holds the checks. With linear reads and the production form, M1
reproduces M0's strengths at Handler's six intervals to 1e-12. The level form matches an adaptive
integrator of the same equations to 1e-7. Dopamine alone and KC spikes alone write exactly
nothing under every form and sensor.

## The level form is refused at the pins

The forward pairing fixes `eta_a` alone, since it is pure depression. The backward ratio is
then at most `W_MAX exp(-D_b)`, whatever `eta_e`, where `D_b` is the -1.2 s pairing's own
depression. From the explant start 1, against the pin's 2.350:

| Scale | Order | `D_b`, the forward's 1.031 | `W_MAX exp(-D_b)` | Best over `eta_e` |
|---|---:|---:|---:|---:|
| saturated | 0 | 2.377 | 0.742 | 0.998 |
| saturated | 3 | 4.132 | 0.128 | 0.258 |
| middle | 0 | 2.412 | 0.717 | 0.996 |
| middle | 3 | 4.735 | 0.070 | 0.162 |
| linear | 0 | 2.367 | 0.750 | 1.059 |
| linear | 3 | 4.932 | 0.058 | 0.143 |

Order 1 sits between at every scale. The -1.2 s pairing's dopamine leaves Fig 5E's dopamine-alone
cAMP, `beta` 5.1 times the coincidence drive, which decays over `tau_a` 2.6 s and is still high
throughout the cue. A kinase reading that level with the terminal active depresses the backward
pairing more than the forward one. Handler's own text makes the point: cAMP is comparable in the
two orders, so it cannot alone encode order. The depression reads the coincident production.

## The production grid

Each variant refit on Fig 6E's pins from the start 1. The development rows select: the pins,
Fig 5E's two shapes, a read at rest and the first post read.

| Variant | Dev held | Held out | Rest, 31 cells | Read at rest | Hige forward | DopR1 fwd | DopR1 bwd | DopR1 cAMP | DopR2 baseline | Off-target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0, candidate b | 4 of 4 | 21 of 32 | 3.086 | 0.0033 | 35.1% | 1.000 | 5.267 | 0.000 | 0.000 | 0.298 |
| saturated, m 0 | 2 | 19 | 7.445 | 0.0113 | 16.7% | 0.813 | 5.492 | 0.203 | 0.000 | 3.201 |
| saturated, m 3 | 1 | 16 | 7.909 | 0.0313 | 20.2% | 0.816 | 6.284 | 0.200 | 0.037 | 1.443 |
| middle, m 0 | 3 | 19 | 6.743 | 0.0047 | 10.0% | 0.933 | 5.563 | 0.068 | 0.000 | 3.920 |
| middle, m 3 | 3 | 19 | 7.316 | 0.0042 | 0.6% | 0.933 | 7.044 | 0.068 | 0.475 | 34.35 |
| **linear, m 0** | **4** | **21** | 4.163 | 0.0034 | 28.8% | 0.958 | 5.159 | 0.042 | 0.000 | 0.571 |
| linear, m 1 | 3 | 21 | 5.082 | 0.0019 | 29.5% | 0.958 | 5.910 | 0.042 | 0.015 | 0.468 |
| linear, m 3 | 2 | 22 | 2.891 | 0.0262 | 27.5% | 0.958 | 6.615 | 0.042 | 0.321 | 0.230 |

Handler reads DopR1 forward 1.230, backward 1.698, cAMP 0.252; Fig 6G's DopR2 explant reads
0.827 of wild type. The misses at the saturated and middle scales are Fig 5E's cAMP shape,
Spearman 0.49 and 0.71 against 0.8, and, at the saturated scale, the first post read keeping
0.06 to 0.36 of the depression. The selection takes the most held-out rows among variants that
hold every development row, so those rows are development data from here on. `selection.M1`
declares the selected refit, `eta_a` 0.0026199 and `eta_e` 0.30480.

## Handler's DopR1 rows name three operations

Every M1 holds the DopR2 rows, Gq's lost potentiation and the single-input controls, as M0 did.
The DopR1 rows name what the vocabulary lacks:

1. **Potentiation with no KC spike after dopamine and no ER release.** Fig 6F's forward pairing
   potentiates 1.230, and Fig 6D reads no forward ER release in any genotype. M1 leaves DopR1
   flies DAMB's Gs, so forward pairing depresses slightly, 0.81 to 0.96. It is within 25% at the
   linear scale and on the wrong side of 1. Pribbenow's Fig 3h names the same missing write.
2. **A DopR1 route into ER release.** Fig 6D's DopR1 backward release is 0.731 of wild type and
   Fig 6F's backward ratio sits below wild type. Under M1, DopR1 never reaches Gq, so the release
   is exactly 1.000 and the backward ratio 5.2 to 7.0. Gs to Gq crosstalk (PKA on the IP3
   receptor, or Epac to a phospholipase) is that operation. No wild-type row identifies its
   coupling, so adding it would be a refit on the mutant.
3. **The residual cAMP needs micromolar dopamine at the pulse.** DAMB's Gs EC50 is 7.37 uM, so
   its share of Fig 6B's 0.25 reaches 0.20 only at the saturated end of the bracket. There
   saturation costs the read at rest and the cAMP shape. The sensor bracket admits both ends,
   and no measurement here decides between them.

## The voltage arm, a module row

`--blocks voltage`, 12 individuals under A at Turner's dilution on TONIC at the stream's level,
150 probed KCs per group, the membrane over the odour and 200 ms after it:

| Group | Of A's KCs | Mean V, mV | Over the hold | Spikes per trial | mAChR-B EC50, nM |
|---|---:|---:|---:|---:|---:|
| called, 3 or more trials of 6 | 679 | -50.28 | +9.72 | 3.558 | 674.1 |
| weak, 1 or 2 trials | 400 | -55.09 | +4.91 | 0.222 | 642.7 |
| silent | 2,982 | -62.22 | -2.22 | 0.066 | 604.2 |

**The weak responders read mAChR-B's EC50 at 0.953 of the called cells', where a gate needs at
most 0.9.** Manoim Wolkovitz's 2.85-fold shift spans 120 mV, and a reliable responder stands
4.8 mV above a weak one. Reading each spike at +40 mV for 1 ms, an assumption, adds 0.6%. At the
measured slope the voltage arm is the constant arm, and a matched constant arm is a smaller
learning rate. The odour's own weak population is at Honegger's criterion: 9.8% of KCs at 0.22
reliability, against his 11% at 0.2 to 0.4. The circuit supplied it and no draw was imposed.

## On the network

`--blocks stream`. The level is re-solved on Fig 4H's CS+ at M1's rests, 4.163 at gamma4's
tiling and 4.234 at gamma1pedc's. One scalar on both gains matches the called cells' MBON05
write after A's reward episode to M0's. That episode's write per group, reward against A alone
from one state, MBON05's gamma4 synapses:

| Group | Output | M0 | M1 |
|---|---|---:|---:|
| called | MBON05 | -0.1129 | -0.1129 |
| weak | MBON05 | -0.0067 | -0.0091 |
| silent | MBON05 | +0.0002 | -0.0025 |
| every group | MBON11 | 0.0000 | 0.0000 |

M1's stream runs at its own level, 1.5647 against M0's 2.002, with the scalar 0.9470 on both
gains. Twelve individuals and their frozen twins, 19A's schedule. M0 was rerun beside it on the
same engine, the kernel's fixed-point sums with the rule in the kernel during heads, and it
reproduces 19A's bundled arm to three decimals on every metric:

| Metric | M0, 19A bundle | M0 | M1 |
|---|---:|---:|---:|
| acquisition, A's Delta d | 0.608 | 0.608 | 0.613 |
| discrimination, A less the lure | 0.099 | 0.099 | 0.056 |
| the lure, of A | 0.837 | 0.837 | 0.908 |
| B after its punishment | -0.633 | -0.633 | -0.624 |
| sparing, A after B | 0.082 | 0.082 | -0.004 |
| extinction over six exposures | 0.116 | 0.116 | 0.016 |
| novel lures at 16, of acquisition | 0.544 | 0.544 | 0.633 |
| weak responders' MBON05 write, of the called cells' | 0.059 | 0.059 | 0.080 |

**At matched acquisition M1 is a worse learner than M0 on the network, not a better one.** It
writes 1.36 times M0's share into the weak responders and more into the silent cells, so the lure
reads 0.908 of A, discrimination halves and extinction nearly vanishes. The causal read spends
its eligibility on the cells the roadmap wanted spared: at the linear scale `G_s` is linear in
dopamine and `E(k)` is the trace itself, so the write goes wherever a trace meets dopamine, as
M0's does, with the refit's larger `eta_a`. M1 misses the eight of 19A's rows M0 misses and
both of 9R's weak-responder rows, 10 of 25. Its sparing row fails as M0's does, through B's cancellation of A on the shared MBON11
input. Evidence: `data/selection-9r-stream.log`, 5,232 s, code `ae2ab3b6cb4eaff1`; the recovery
row's 6.978 divides by an extinction of 0.016 and carries no weight.

## Limits

- The one-KC instrument commands its cue. The level form's refusal and the grid are read there,
  and the network enters only at the selected variant.
- The scale is carried across the bracket, not identified. A pulse unit in micromolar needs the
  sensor's own occupancy under Handler's train.
- The sensor's `K` 3 and orders 1 and 3 are declared, not measured. A steeper sensor at a lower
  `K` is not in the grid.
- `beta`, `tau_a`, `tau_i` and `tau_e` were fitted to Fig 5E's shapes as observables and are
  kept, so a form that moves the shapes is judged on constants fitted without it.
- Manoim Wolkovitz's EC50 has two points and no Boltzmann; a steeper local dependence between
  them would change the voltage row, and no recording gives one.

## Sources

Handler 2019 Figs 2E, 5C, 5E, 6B, 6D to 6G and S7D, `build_handler.py`, and its text on
comparable cAMP in both orders. Himmelreich 2017, Cell Reports 21:2074, Fig 3's EC50s and Fig
1B's cAMP. Sun 2018 for GRAB-DA1m's 130 nM EC50. Manoim Wolkovitz 2026, Curr Biol 36(4):954,
Fig 3A. Manoim 2022, Curr Biol 32(20):4438, Fig 5B. Honegger 2011 and Turner 2008 through
[the gate](gate.md). Pribbenow 2022 through [persistence](persistence.md).
