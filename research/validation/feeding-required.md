# The required circuit

Why the feeding identity misses five of Shiu, Sterne 2022's required sugar types, after
[the GNG117 pair](feeding-pair.md) and its failed confirmation. Logs are in `data/solver/`. Every
seed here is a development seed; reserved seeds are listed in the [contract](contract.md#verdicts).
The model is the frozen `feeding-pair` identity, seeds 87 to 104, sugar at 100 Hz.

**The output-branch factorial** (`branch-factorial.log`; Astra's design). Each source's output edges
are cut by recipient class (`Connectome.scaled(source, class, 0)`), the source and network live.
A recipient's class is the sign of its routed fast output in the resolved model; default-signed
cells (no consensus or FlyWire transmitter) are kept apart as ambiguous. The table gives MN9's sugar
spikes over 250 to 800 ms, both cells, against 21.4 intact; mean change over 18 seeds, SE about
0.5.

| Source (fly) | Excitatory recipients cut | Inhibitory cut | Silenced | Interaction |
|---|---:|---:|---:|---:|
| Clavicle (required; model right) | −12.6 | +3.0 | −8.6 | +1.1 |
| Rattle (required; model wrong) | +1.4 | +0.7 | +2.5 | +0.3 |
| Zorro (required; wrong) | +1.3 | −0.3 | +2.0 | +0.9 |
| FMIn (required; wrong) | +0.1 | −0.1 | −0.4 | −0.4 |
| G2N-1 (required; wrong) | −0.6 | +0.4 | +0.3 | +0.6 |

- No blank fired and no arm saturated MN9 (maximum 27).
- No interaction is detected at this resolution (each within about 1.5 SE).
- **Clavicle's** effect is excitatory and sits in one recipient type: cutting it onto GNG585 alone
  costs 8.2 spikes.
- **Rattle's and Zorro's** excitatory branches suppress MN9. Cutting either onto GNG029 alone gives
  +1.9, about the whole branch's effect; in a recurrent network that does not make GNG029 the only
  route.
- **FMIn and G2N-1** reach MN9 with almost no effect either way, at 114 and 152 Hz under the SEZ
  depression (resource 5 to 7%, [the latch-free model](feeding-latchfree.md)).
- The missed positives therefore have at least two causes, not one shared GNG130 explanation.

**Where recruitment may fail** (sugar rates over 250 to 800 ms; gap is v_th − v_rest, the resting
distance, not the voltage reached under sugar; projections in
synapses onto MN9's excitatory and inhibitory premotors, cells with 20 or more onto MN9):

| Recipient | Fed by | Hz | Gap mV | Onto excitatory / inhibitory premotors |
|---|---|---|---:|---|
| GNG585 | Clavicle | 30 to 57 | 13.3 | +1215 / +64 |
| GNG143 | Rattle, FMIn | 1.5 to 4.6 | 13.3 | +486 / +140 |
| GNG029 | Rattle, Zorro | 0.2 to 0.4 | 13.3 | +77 / +583 |
| DNge173 (Bract) | Rattle | 0 | 29.6 | +368 / +309 |
| DNge023 | Rattle | 0 | 29.6 | +3 / +9 |
| GNG108, GNG120 | GNG585 | 16 to 34 | 0.9 | premotors: +381, +443 onto MN9 |

- Most third-order targets of the second-order sugar types rest 13 mV (central) or 30 mV
  (descending, under the fitted descending threshold of +11.1 mV) below threshold and stay near
  silent; how near sugar brings them is read below. Clavicle, undepressed at 157 Hz with 178 synapses onto GNG585, is the one source that
  clears its gap.
- GNG029 is cholinergic in MaleCNS at 0.946 (type-level confidence over 1,519 predictions), and
  DNge051 and GNG130 are GABAergic at 0.88 and 0.86. A sign error is not a supported explanation
  for Rattle's and Zorro's suppression.
- **Hypothesis:** the required circuit's mismatch is a recruitment failure at the third-order
  layer. The fitted thresholds and the SEZ depression leave one route, Clavicle → GNG585 → GNG108
  and GNG120, able to carry sugar to MN9. Untested; Usnea's peptide hypothesis is separate.

**Voltage under sugar** (`gng143-recruitment.log`, part A; distance to threshold over 250 to 800
ms, median over seeds; blank: every cell at its resting distance).

| Cell | At rest | Median under sugar | 99th percentile | Hz | R ge, R gi |
|---|---:|---:|---:|---:|---|
| GNG143 (2) | 13.3 | 4.5, 5.6 | 1.1, 1.3 | 4.6, 1.5 | 0.36, 0.16; 0.32, 0.21 |
| GNG029 (2) | 13.3 | 6.3, 6.0 | 2.2, 2.0 | 0.2, 0.4 | 0.35, 0.34; 0.34, 0.29 |
| GNG585 (3) | 13.3 | 3.8 to 7.5 | 0 to 0.1 | 29 to 57 | 0.62 to 0.77, 0.10 to 0.25 |
| DNge173, Bract (2) | 29.6 | 25.0, 27.2 | 20.5, 23.6 | 0 | 0.16, 0.17; 0.09, 0.20 |
| DNge023 (2) | 29.6 | 26.5, 25.2 | 16.1, 12.3 | 0 | 0.14, 0.25; 0.13, 0.04 |
| GNG171 (2) | 13.3 | 12.0, 12.8 | 10.9, 11.6 | 0 | 0.06, 0.13; 0.04, 0.15 |

The central recipients come within 1 to 2 mV of threshold under sugar; the resting distance
overstated their gap. The descending recipients stay 12 to 24 mV away.

**GNG143's recruitment factorial** (part B; Astra's design). The source's path onto GNG143 intact or
cut, crossed with GNG143's threshold offset. The offsets were fixed by rule before any outcome:
d = 1.22 mV, the distance from threshold to GNG143's 99th-percentile sugar voltage, giving 0, d/3,
2d/3 and d. MN9 spikes are against 21.4 intact; no blank fired.

| Source | GNG143 Hz, path intact / cut, offset 0 to d | Premotor Hz | Path's MN9 contribution | Silencing effect |
|---|---|---|---|---|
| FMIn (190 synapses) | 3.1 / 1.8 to 4.4 / 3.0 | 19.8 to 20.1 | −0.8 to +0.1 | +0.5 to −0.6 |
| Rattle (191 synapses) | 3.1 / 1.5 to 4.4 / 2.8 | 19.8 to 20.1 | −0.5 to 0 | −2.5 to −1.9 |

- Both sources drive GNG143: each path carries about half its sugar rate.
- The offset raises GNG143 about equally with the path cut, so it adds generic excitability rather
  than rescuing the path.
- GNG143's extra spikes leave its premotor targets (GNG108, GNG134, DNge062), already near 20 Hz
  from GNG585, unchanged. MN9 does not move, and neither source's silencing effect grows.
- **The prediction fails at its third step.** GNG143 is recruitable, and the bottleneck lies
  downstream: a few hertz added to premotors the Clavicle route already drives do not reach MN9.

**The descending-threshold audit** (`descending-audit.log`; Astra's rollback). Knob 0 (fitted
+11.1 mV, start 4.25) at 11.1, 9, 7 and 5 mV, everything else frozen, seeds 87 to 104. The required
panel is session-settled per-seed ratios, not the scorecard's fresh jobs.
- **What wakes:** mostly non-gustatory descending neurons. DNpe030 goes from 4.7 to 43.6 Hz and
  DNp44 from 0 to 19.6 under sugar; DNg67 already fires 140 Hz at 11.1. Of the cells taking 50 or
  more synapses from the required types, only DNge098 and DNge080 pass 1 Hz, at 1 to 2 Hz. Bract
  stays silent.
- **Unchanged:** MN9's sugar response (20.8 to 21.6 spikes), network rates, silent blanks, and the
  required panel at every setting:
  - Clavicle called (0.58 to 0.63);
  - Roundup falsely called (0.48 to 0.54);
  - Rattle, Zorro, FMIn, G2N-1 and Usnea at 0.95 to 1.17.
- **Rows on block 87:** from none, 1 to 3 violating seed-rows (Clavicle and bitter, by up to
  2.7 Hz), no other misses.
- **Reading:** across 5 to 11 mV the knob neither hides the gustatory descending routes nor sets
  the required calls. Its effect on these rows is at the tails; what it compensates for lies
  outside them.

**Where the required circuit stands.** Recruitment at the third-order layer is not the bottleneck:
GNG143 is recruitable, and the descending routes stay out of reach and uncalled at any tested
threshold. MN9's sugar drive runs through one route, Clavicle → GNG585 → GNG108 and GNG120. The
other relays' routes either reach MN9's inhibitors (GNG029) or add a few hertz to premotors that
route already drives (GNG143); FMIn's and G2N-1's outputs sit under the SEZ depression.
Shiu, Sterne 2022's flies lose the behaviour without each required type; the binding rule calls a
type required when MN9 under its silencing falls to 0.8 of control or less, and here only Clavicle's
does.

**Against Shiu's model on MaleCNS** (`his-contract.parquet`, six seeds; seeds required-called).

| Type (fly) | Shiu on MaleCNS | This model |
|---|---|---|
| G2N-1 (required) | 6 of 6 | none |
| Clavicle (required) | 5 of 6 | every seed |
| FMIn (required) | 2 of 6 | none |
| Usnea (required) | 1 of 6 | none |
| Rattle, Zorro (required) | none | none |
| Roundup (not) | 6 of 6 | every seed |
| Bract, Phantom (not) | 2 of 6 each | none; Phantom once at confirmation |

- His ratios swing widely across seeds (Rattle 0.91 to 2.68) on small MN9 counts.
- **Shared by both models:** Rattle and Zorro are never required, and Roundup always is. Roundup is
  GNG108, MN9's strongest excitatory premotor (381 synapses) and GNG585's main target.
- **This model's own:** G2N-1, which his model gets right. Its effect here is depression-muted, and
  undepressed it turned suppressive (arm C, [the latch-free model](feeding-latchfree.md)).
- **His published FlyWire model** (Supp Table 2, column 6; silencing ratio, called at 0.8 or less):
  - Zorro 0.77 called, and G2N-1 0.62 called;
  - Rattle 0.86, excitatory but under the cut;
  - Roundup 0.67, falsely called;
  - FMIn 1.31 and Usnea 1.23 missed.
- **Reading:**
  - Roundup's false call is a shared failure of the tested models. It may come from shared
    dynamics assumptions, graph features, mapping, the intervention model or the readout.
  - Rattle and Zorro are graph-associated discrepancies worth investigating. Attributing them to
    MaleCNS wiring needs the same dynamics, stimulation, mapping and scoring on both graphs; the
    published FlyWire ratios come from a different protocol. Rattle's 0.86 is a positive modelled
    effect that still misses the cut.
  - G2N-1 is the one miss this model adds. Calling it right with Clavicle kept would read 0.5
    against 0.417.
- **Open hypothesis:** the fitted +10.5 mV drive on MN9's inhibitory premotors (knob 4, unsourced,
  absent from Shiu's dynamics) changes G2N-1's net effect. Arm C exempted 21 cells, so its
  suppressive G2N-1 is not G2N-1's depression alone, and GNG130 explained little of it.

**G2N-1: depression × inhibitory-premotor drive** (`g2n1-interaction.log`; Astra's six settings).
G2N-1 (GNG232) is at the current SEZ depression or alone undepressed (static resource 1). Knob 4 is
at 10.5, 5.25 or 0 mV, everything else frozen; seeds 87 to 104. MN9 sugar spikes; the effect is
intact minus G2N-1 silenced. Transmitted is the summed resource at G2N-1's spikes over 250 to
800 ms, reconstructed from its trains.

| G2N-1 | Drive mV | S | Effect | Transmitted | MN9 R gi, intact / silenced | B/S | Bitter, Clavicle violations |
|---|---:|---:|---:|---:|---|---:|---|
| depressed | 10.5 | 21.4 | −0.3 | 8.6 | 0.062 / 0.062 | 0.37 | 0, 0 |
| depressed | 5.25 | 23.4 | +0.1 | 8.6 | 0.023 / 0.024 | 0.35 | 0, 0 |
| depressed | 0 | 23.4 | −0.3 | 8.7 | 0.021 / 0.021 | 0.38 | 1, 2 |
| undepressed | 10.5 | 19.7 | −2.1 | 169 | 0.072 / 0.062 | 0.44 | 3, 0 |
| undepressed | 5.25 | 21.6 | −1.8 | 169 | 0.035 / 0.024 | 0.40 | 2, 0 |
| undepressed | 0 | 22.2 | −1.5 | 169 | 0.030 / 0.021 | 0.42 | 4, 1 |

- No setting calls G2N-1 required on any seed (median ratio 0.98 to 1.12). No blank fired.
- **Undepressed,** G2N-1 transmits about 20 times more and turns net suppressive, adding about 0.01
  of R gi onto MN9 with R ge unchanged (0.174 against 0.173).
- **Lowering the inhibitory drive** cuts MN9's baseline inhibition by two thirds and shrinks
  G2N-1's suppression only from −2.1 to −1.5. It never reverses it.
- **The hypothesis fails:** neither factor alone, nor both, restores G2N-1's excitatory effect.
  Depression hides a suppressive G2N-1, and its excitatory routes do not reach MN9's excitation.

**Undepressed G2N-1 by output branch** (`g2n1-branches.log`; static resource on G2N-1 alone, knob 4
at 10.5; MN9 intact 19.7).

| Arm | MN9 | GNG108 (Roundup) Hz | MN9 R ge | MN9 R gi |
|---|---:|---:|---:|---:|
| intact | 19.7 | 52.8 | 0.174 | 0.072 |
| excitatory branch cut | 19.5 | 29.5 | 0.169 | 0.067 |
| inhibitory branch cut | 21.8 | 53.3 | 0.186 | 0.066 |
| silenced | 21.7 | 30.2 | 0.173 | 0.062 |

- G2N-1's excitation reaches MN9's strongest excitatory premotor, almost doubling GNG108's rate,
  and moves MN9 by 0.2 spikes. Cutting it onto GNG108 alone gives −1.6 ± 0.6.
- Its suppression is inhibitory: cutting it onto GNG041 alone (403 synapses) gives +1.9 ± 0.4.

**The premotor asymmetry** (resolved rule table). All 20 of MN9's excitatory premotors, 2,784
synapses onto MN9, sit under the SEZ cholinergic depression: release 0.388, recovery 345 ms. A
depressed sender's transmitted rate r / (1 + u r τ) saturates at 1 / (u τ) ≈ 7.5 Hz, so GNG108
going from 30 to 53 Hz raises its output by about 9%. All 29 inhibitory premotors, 2,813 synapses,
are undepressed and transmit linearly.
- **Hypothesis:** the depression's cholinergic, name-prefix scope attenuates MN9's excitation and
  leaves its inhibition's transmission linear given its spike trains.
  - Added drive into a relay with mixed outputs then nets out suppressive.
  - Silencing a relay rarely drops MN9 by a fifth while the premotors sit above the knee.
  - Removing Clavicle, itself undepressed, is what takes them below it.
- The depression is a fitted, unsourced knob ([mechanisms](mechanisms.md)). Untested.

**The output stage, replayed** (`mn9-output-stage-g2n1.log`; Astra's design). MN9 and its 348 senders
on the real kernel. The senders are forced terminals replaying their recorded spikes under their
own rule rows. The dynamic replay reproduces the live MN9 count on every seed and condition. Then
only the 20 nominated excitatory premotors, 2,784 of MN9's 3,377 excitatory synapses, carry a fixed
resource instead of their dynamic one:
- each factor is the cell's mean resource at its 250 to 800 ms spikes in the intact sugar control,
  pooled over seeds and applied unchanged to every condition;
- three premotors silent in the control keep their dynamics;
- inside the sub-network a sender projects onto MN9 only, so the override is specific to the
  premotor → MN9 edges. GNG117's reciprocal depression lives in the recorded trains.

This removes rate-dependent attenuation at a matched operating point; it is not a linearization.
Factors run from 0.13 (GNG108) to 0.39 (GNG134), and 1.0 for rarely firing DNge cells.

| Undepressed G2N-1, seeds 87 to 104 | Intact | G2N-1 silenced | Effect | Transmitted, intact / silenced | MN9 R ge, silenced |
|---|---:|---:|---:|---|---:|
| dynamic resource | 19.7 | 21.7 | −2.06 ± 0.46 | 38.4 / 39.5 | 0.175 |
| fixed factors | 19.9 | 18.7 | +1.22 ± 0.44 | 38.4 / 36.5 | 0.152 |

- The control is preserved: S 19.7 against 19.9, R ge 0.176 in both, transmission equal by
  construction.
- Under the dynamic resource, silencing G2N-1 lowers its premotors' rates and slightly raises
  their transmitted output, which is the saturation. With fixed factors the rate drop transmits
  (−5%), and G2N-1 turns net excitatory.
- **So the recorded premotor trains carry G2N-1's excitatory signal, and the output stage's
  depression hides it.** It does not reach the binding rule here (median ratio 0.91).
- The replay freezes MN9's effects on the network, so a live test is still owed.

**The original candidate's panel through the same replay** (`mn9-output-stage-original.log`; a
silenced type's own edges onto MN9 are cut, as Roundup's are; dynamic replay exact on all ten
conditions). MN9 effect, intact minus silenced, and seeds called of 18:

| Type (fly) | Dynamic | Fixed | Called | Type (fly) | Dynamic | Fixed | Called |
|---|---:|---:|---|---|---:|---:|---|
| Clavicle (req) | +8.6 | +11.6 | 18 → 18 | Usnea (req) | +1.4 | +1.4 | 1 → 0 |
| FMIn (req) | +0.4 | +0.5 | 1 → 0 | Roundup (not) | +10.4 | +13.7 | 18 → 18 |
| G2N-1 (req) | −0.3 | +0.3 | 0 → 0 | Phantom (not) | −0.4 | −0.6 | 1 → 0 |
| Rattle (req) | −2.5 | −1.3 | 0 → 0 | Bract (not) | 0 | 0 | 0 → 0 |
| Zorro (req) | −2.0 | −1.0 | 0 → 0 | | | | |

- Fixing the output stage rescues no required call. It strengthens the two hubs and halves Rattle's
  and Zorro's suppression.
- FMIn's and G2N-1's signals stay near zero, already compressed at their own depressed outputs one
  stage upstream.
- **Reading:** the fitted depression attenuates transmission at the relay and premotor-output stages.
  In the G2N-1 contrast, removing G2N-1's own depression and replacing the premotor → MN9
  attenuation with matched fixed factors reveals an excitatory effect. Neither has restored the
  required call live. The dynamic case also distorts: lower premotor rates transmitted more,
  through timing and resource history, beyond the mean-field formula.
