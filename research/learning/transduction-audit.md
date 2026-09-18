# Step 4's audit: the stimulation-to-measurement chain

Six assumptions sit between Handler's ATP pulse and Hige's spike count. This record measures
each one and says whether candidate b survives it, whether a refit of the two gains absorbs it,
or whether a row moves. The plan is
[2026-09-16-step4-audit](../../docs/plans/2026-09-16-step4-audit.md); the working rule and the
candidate table are in [tonic writing](tonic-writing.md). Evidence: `data/learning-audit.log`
and `.parquet`, `data/build-hige.log`, 23 variants in 91.5 s. Every number is a model result on
`learning.OneKC` or a digitizer read, unless labelled an assumption.

## Method

`python -m learn2fly.learning.learning --audit` runs each item as one change from candidate b and prints the
candidate table's nine columns per variant. The transduction items run twice: once at candidate
b's own instrument gains, once after `OneKC.solve` refits `eta_a` and `eta_e` on Handler's two
pinned ratios. A row has moved only when the refit fails to restore it. Candidate b's baseline
row on the instrument: Hige forward 35.1%, one-pulse CS- 4.7%, rest 3.086 at 31 tiling cells
and 3.118 at one, tonic tau 323.3 min, a read at rest moving 0.0033, first post 1.088, S4 at
40 min 0.647, 14 of 17 rows held.

## The verdicts

| Item | Verdict |
|---|---|
| 1. The burst count and the decline within a train | Candidate b stays over 12 to 16 spikes. The refit absorbs the count on every silent row. At 19 spikes under per-spike release the -6 s tail flips to a miss. The tonic tau scales with the count, 236 to 384 min |
| 2. The tonic rates' distribution and correlation | Candidate b stays. No silent row moves at all. The KC baseline's spread is the one that matters: it lowers the rest 35% and triples the read at rest, which still holds |
| 3. A forward sensor between clearance and the 1.9 s e-fold | The refit absorbs the sensor: 14 of 17 under both sensor settings. A saturated sensor makes clearance 2.45 times faster, drops the rest from 3.09 to 1.11 and worsens S4 from 0.647 to 0.758. Candidate b is the conservative choice |
| 4. The whole-cell map | Both maps reported. Only the conditional map is admissible, because the fixed share cannot express Hige's 90% charge fall at any strength. It moves Hige forward 35.1% to 41.2% and S4 0.647 to 0.585. No verdict flips |
| 5. The silent fits' start | **Moves, and no refit absorbs it.** The two-gain refit from the tonic rest does not reach Handler's pinned ratios at all. Read at candidate b's gains from the rest, Handler's zero crossing leaves its window and the Spearman falls to 0.54 against the 0.8 bound |
| 6. Which observable each bound sits on | No verdict flips. Every Hige bound sits on spikes; the model predicts charge. One threshold fitted on Hige's own paired cells restates them, and the forward miss is larger than the declared bound shows |

## Item 1: the burst count and the decline within a train

`build_hige.py` reads S2D at 18.5, 17.3, 16.8 and 12.4 spikes per 1 ms pulse over four cells,
and S2A at 13.3, 11.2, 10.6 and 9.9 across a four-pulse train, n 10 trials, SEM 0.10 to 0.16.
The two readings of what the count controls are separated here. Under **per-spike release** the
dose per spike stays 1/16 and a 12-spike pulse delivers 12/16 of a unit. Under **per-pulse
release** the normalizer follows the count, so a pulse always delivers one unit and only the
spontaneous spike's share changes. Counts are rounded to 12, 16 and 19; the declining train is
13, 11, 11, 10, with the last count repeating on Handler's fifth pulse.

| Variant | Hige forward | one-pulse CS- | rest, 1 cell | tonic tau, min | S4 at 40 min | held of 17 |
|---|---:|---:|---:|---:|---:|---:|
| b, 16 per spike | 35.1% | 4.7% | 3.118 | 323.3 | 0.647 | 14 |
| per-spike, 12 | 33.3% | 4.5% | 2.153 | 252.0 | 0.713 | 14 |
| per-spike, 19 | 35.3% | 4.8% | 3.636 | 360.1 | 0.624 | 13 |
| per-spike, S2A's train | 34.0% | 5.6% | 1.940 | 235.9 | 0.713 | 14 |
| per-pulse, 12 | 35.0% | 4.7% | 3.079 | 243.0 | 0.681 | 14 |
| per-pulse, 19 | 35.1% | 4.7% | 3.045 | 383.6 | 0.637 | 14 |
| per-spike, 12, frozen gains | 18.4% | 3.0% | 3.118 | 323.3 | 0.768 | 13 |
| per-spike, 19, frozen gains | 46.2% | 6.0% | 3.118 | 323.3 | 0.581 | 13 |
| per-spike, train, frozen gains | 14.5% | 3.4% | 3.118 | 323.3 | 0.785 | 13 |

The refit absorbs the count. Across 12 to 19 spikes the refitted Hige forward spans 33.3 to
35.3%, where the frozen rows span 14.5 to 46.2%, a threefold swing. The frozen rows at 12
spikes and on S2A's train also lose Hige's CS-, at 6.1% and 4.8% against the 10 to 45% band;
the refit restores it. **The one row the refit does not hold is Handler's -6 s tail at 19
spikes per pulse.** That comes from overdosing the commanded train by 19/16, not from the count
itself: per-pulse release at 19, where a pulse still doses one unit, holds the tail.

The tonic tau is not absorbed, because the gains are fit on a silent background. It tracks the
spontaneous spike's share, 252, 323 and 360 min at per-spike counts 12, 16 and 19, and 243 and
384 min at per-pulse counts 12 and 19. Every value stays in Berry 2012's hours. S2A's declining
train gives the shortest relaxation of the set, 236 min, and the lowest rest, 1.94.

## Item 2: the tonic rates' distribution and correlation

`learning.poisson` draws each cell's rate as a shared gamma factor times a per-cell one, both
mean 1, so the declared mean rate is exact and the rates' correlation is
`shared^2 / ((1 + shared^2) (1 + cv^2) - 1)`. The spreads are assumptions: no source gives a
per-cell PPL1 or PAM rate. Turner 2008's KC baseline is 0.1 +/- 0.4 Hz, n 71, so its CV is 4.

| Variant | rest, 31 cells | read moves, 31 | rest, 1 cell | read moves, 1 | S4 at 40 min | held |
|---|---:|---:|---:|---:|---:|---:|
| b | 3.086 | 0.0033 | 3.118 | 0.0038 | 0.647 | 14 |
| DAN cv 0.5 | 3.095 | 0.0033 | 3.046 | 0.0040 | 0.638 | 14 |
| DAN cv 1 | 3.048 | 0.0029 | 2.966 | 0.0088 | 0.648 | 14 |
| DAN shared 0.5 | 3.024 | 0.0033 | 3.046 | 0.0040 | 0.638 | 14 |
| DAN shared 1 | 2.913 | 0.0049 | 2.966 | 0.0088 | 0.648 | 14 |
| KC cv 4 | 2.007 | 0.0094 | 2.021 | 0.0109 | 0.680 | 14 |

An unperturbed pool keeps drawing its cell identities with `p=None`, since an explicit uniform
`p` reseeds the stream; a DAN-only spread therefore leaves the KC draw bit-identical to the
baseline's. Every silent row is identical to four decimals across the whole set, because the
gains are fit without background. The tonic rows move at second order only: correlated DAN
firing at correlation 1 lowers the rest from 3.086 to 2.913 and raises the read at rest from
0.0033 to 0.0049, since the clearance saturates on the bunched dopamine a correlated pool
delivers. The single tiling cell reads the shared and the per-cell knobs identically, as it
must, since one cell's shared factor is its own spread.

**The KC baseline's spread is the item that matters.** At Turner's CV the rest falls 35% to
2.007 and a read at rest moves 0.0094 rather than 0.0033, still inside the trial CV of 0.0155.
S4 worsens from 0.647 to 0.680. Candidate b stays under every setting tested.

## Item 3: a forward sensor between clearance and the 1.9 s e-fold

`learning.sensor` pins `vmax` so that the **fluorescence**, not the dopamine, e-folds at
Handler's Fig 5C 1.9 s, with the sensor state `ds/dt = k_on D (1 - s) - k_off s` at DA1m's
`k_off` of 1/0.7 s and a declared half-saturating dopamine `k` in pulse units. A sensor held
above its half-saturating level decays more slowly than the dopamine driving it, so this item
can only make clearance faster: `vmax` rises from 0.001521 to 0.003727 at `k` 0.05, 2.45 times
faster, and to 0.001710 at `k` 10, near the linear limit.

| Variant | Hige forward | one-pulse CS- | rest, 1 cell | tonic tau, min | S4 at 40 min | held |
|---|---:|---:|---:|---:|---:|---:|
| b | 35.1% | 4.7% | 3.118 | 323.3 | 0.647 | 14 |
| sensor k 0.05 | 30.7% | 4.7% | 1.112 | 272.6 | 0.758 | 14 |
| sensor k 0.05, frozen gains | 7.5% | 2.8% | 3.083 | 323.3 | 0.840 | 13 |
| sensor k 10 | 34.5% | 4.6% | 2.735 | 331.7 | 0.658 | 14 |
| sensor k 10, frozen gains | 30.5% | 4.3% | 3.129 | 323.3 | 0.671 | 14 |

The refit absorbs the sensor on every Handler bound, including the -6 s tail, at both settings.
Frozen, the saturated sensor also loses Hige's CS- at 2.5%. What the refit does not absorb is
the resting point: at `k` 0.05 the rest falls from 3.118 to 1.112 and S4 worsens from 0.647 to
0.758, because faster clearance separates Hige's sparse 2 Hz pulses further still. **Candidate
b is the conservative choice**: a sensor model moves the induction transfer in the direction
that already misses, so adopting it would not close Hige forward.

The release-limited and uptake-plus-diffusion alternatives are not run as separate variants.
Under release-limited reading, the 1.9 s decay is the DAN's release tail and stops pinning
`vmax` at all, so clearance becomes a free constant, bracketed by the 0.1 s and 0.7 s rows
already in the [candidate table](tonic-writing.md). Vickrey 2013 supplies the saturable form,
not its value, and its measurements are larval. **One fluorescence decay cannot separate the
three, and this audit does not choose between them.** What it establishes is the direction: the
sensor's own kinetics never license clearance slower than the fluorescence suggests.

Sun 2018's own fly data support clearance as the decay's source: 3 uM cocaine lengthens the
DA1m decay at p 0.025 and DAT-RNAi at p under 0.001 (Figs 3L to 3O).

## Item 4: the whole-cell map

The fixed-share map `1 - 0.78 (1 - r)` reduces MBON11's whole cell by at most 78%, at `r` 0.
Hige measures a 90% +/- 3.7% charge fall in Fig 3D and 77.5% in Fig 4H. **The fixed-share map
cannot express Fig 3D's number at any dosed strength.** The conditional map
`(0.22 + 0.78 s r) / (0.22 + 0.78 s)`, which weighs the dosed contacts by their own resting
strength `s` rather than by their anatomy, has a ceiling of 91.7% at the gamma1pedc rest 3.118.
That is a structural argument, not a fit: only the conditional map is admissible against
Fig 3D. Under it Hige forward reads 41.2% against 35.1%, the one-pulse CS- 5.5% against 4.7%,
and S4 at 40 min 0.585 against 0.647. Neither crosses its bound and the held count stays 14 of
17. `whole_cell` keeps the fixed share as its default and takes `rest` as a declared
alternative, so no constant the network reads has changed.

## Item 5: the silent fits' start

Handler's explant carries an in-vivo history, so its KC-to-MBON strengths at the start of his
experiment are the tonic rest, not 1. The rest is a fixed point of the gains, so the variant
refits at the declared start, measures the rest those gains give, 3.086, and refits from it.
That refit does not work: `OneKC.solve` terminates at a residual of 0.395 in log strength, a
factor of 1.48 on a pinned ratio. **Handler's forward and backward pins are jointly unreachable
from the tonic rest with two gains.**

The reachability grid separates that from a solver artifact. Over 900 gain pairs spanning
`eta_a` 1e-6 to 3e-3 and `eta_e` 5e-3 to 50, the best joint residual is 0.349 from the rest
against 0.132 from a start of 1, where the continuous solver then reaches 1e-7. The grid's own
resolution floors it at 0.132, so the comparison is 2.6 times that floor against a start the
solver closes completely. The ceiling is why: the backward pin needs 2.350 times the start,
7.25 against `W_MAX` 8, so the potentiation term's headroom falls from 7 at a start of 1 to
4.91, and the gains that push the backward point higher also lift the forward point above its
pin.

Read instead at candidate b's own gains from the rest, the silent rows move and two Handler
bounds break:

| Variant | -6 s tail | crossing | Spearman | Hige forward | one-pulse CS- | held |
|---|---|---|---:|---:|---:|---:|
| b, start 1 | holds | holds | 1.00 | 35.1% | 4.7% | 14 |
| b, start at the rest 3.086 | holds | **MISS** | **0.54** | 45.3% | 4.7% | 12 |

The zero crossing leaves the -1.2 to 0 s window and the rank correlation against Fig 2E falls
from 1.00 to 0.54. The joint item 4 and 5 variant fails its refit for the same reason as item 5
alone. **The start is load-bearing and no refit absorbs it.**

Roadmap decision, not a finding: declare the start. `learning.FIT_START` is 1.0 and enters
`python -m learn2fly.learning.learning --fit`'s identity settings, so a fit from any other start is a different
model identity. Raising `W_MAX` or refitting on a ratio-free observable are both new fits
selected on the same development data, and neither is taken inside step 4; the unreachable
tonic-rest refit goes to step 9's induction rows, where the tiling count and the dose-response
are tested before any fitted constant. The headroom is the reason to keep the decision visible:
4.91 available against the 7.25 the backward pin needs, under `W_MAX` 8.

## Item 6: which observable each bound sits on

Hige reports two observables of the same pairing. Fig 1F gives an 80% +/- 5.7% fall in
odour-evoked spikes, n 7. Fig 3D gives a 90% +/- 3.7% fall in EPSC charge under QX-314, n 5.
Both count the same 0 to 1.4 s window with the spontaneous rate subtracted. Across those two
experiments charge falls further than spikes, which would make the readout compressive. That
reading is an artifact of comparing different cells under different protocols.

**Figs 4E and 4H record both observables in the same six cells** (`build_hige.fig4`). The CS+
falls to 0.107 of pre in spikes and 0.226 in charge. The CS- falls to 0.619 in spikes and
0.665 in charge. Spikes fall further than charge in both odours, so the readout expands, as the
review assumed. One threshold on the normalized charge axis fits both: reading the spike count
as `(c - t) / (1 - t)` in the normalized charge `c` gives `t` 0.132 from the CS+ and 0.120 from
the CS-, agreeing to 0.012 on two independent odours. The audit uses their mean, 0.126.

The model's compartment strength maps to synaptic charge, not to spikes. Restating each
declared bound on the charge axis with `c = t + (1 - t) s`:

The instrument and the network read the same bounds on different populations: the instrument
averages background draws on one KC, the network averages MBON11's 38 cued cells
(`data/learning-final.log`). Both are given.

| Bound | Hige's observable | Declared | On charge | Instrument | Network |
|---|---|---|---|---:|---:|
| Hige forward | spikes, Fig 1F 80% fall | at least 60% fall | 69.9% fall | 35.1% | 35.0% |
| Hige CS- | spikes, Fig 1F | 10 to 45% fall | 8.7 to 39.3% | 11.7% | 9.7% |
| One-pulse CS- | spikes, Fig S6I 20 +/- 6.3% | 7 to 33% fall | 6.1 to 28.8% | 4.7% | 3.1% |
| S4 CS+ at 40 min | normalized spikes, Fig S4C | at most 0.5 of pre | at most 0.563 | 0.647 | 0.638 |

No verdict flips. The declared 60% was already a lenient charge bound taken knowing Hige reads
90% ([timing rule](timing-rule.md)), and the charge restatement of Fig 1F's 80%, 69.9%, sits
above it: the forward miss is larger than the declared bound shows, not smaller. The CS- and
one-pulse bands widen downward by 1 to 4 points, and the S4 bound loosens from 0.5 to 0.563
while the model reads 0.647. `HIGE_BOUNDS` and `RETAINED` keep their declared values; this
table is the evidence for whether step 7 enters on restated ones.

## Limits

Item 2's per-cell spreads have no source and stay a sensitivity. Item 3's three clearance
alternatives are not identifiable from one fluorescence decay. Item 5 leaves an open question,
not a fix: no preparation history in the sources pins the strength at which Handler's explant
starts. The audit does not reopen the induction gap. The dose-response that Hige forward and
S4 need is step 9's, and the matched-history contrast benchmark is step 7's.

## Sources

Hige 2015 Figs 1F, 3D, 4E, 4H, S2A, S2D, S4C and S6I, digitized by `build_hige.py` where the
text gives no number. Handler 2019 Fig 5C for the 1.9 s train decay and Fig S6A for the DAN
GCaMP that counts no spikes. Sun 2018 for GRAB-DA1m: EC50 130 nM, rise 60 +/- 10 ms under a
saturating puff, off 0.7 +/- 0.06 s by haloperidol displacement in cultured cells, about 3 s in
nucleus accumbens slices after ten pulses at 100 Hz, and Figs 3L to 3O in flies. Vrontou 2021
Fig 4Q for the 0.889 Hz, mean traces only. Turner 2008 for the KC baseline, 0.1 +/- 0.4 Hz,
n 71. Vickrey 2013 for saturable uptake as a form, measured in larva.
