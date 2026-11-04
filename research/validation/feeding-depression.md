# The SEZ depression's side effect

The output stage between MN9's premotors and MN9, after [the required circuit](feeding-required.md).
Logs are in `data/solver/`. Every seed here is a development seed; reserved seeds are listed in
the [contract](contract.md#verdicts). The model is the frozen `feeding-pair` identity, seeds 87
to 104.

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

**The live bridge** (`live-output-stage.log`, `live-output-stage-screen.log`; Astra's design).
`Connectome.edge_x` ([connectome](../../docs/simulation/connectome.md)) fixes the release factor on
the 20 premotors' edges onto MN9 alone. Every other edge, GNG117's reciprocal ones included, keeps
the sender's dynamic resource.
- **Calibration:** each premotor's factor is its mean resource at spikes in its own model's intact
  sugar control, pooled over seeds and applied unchanged everywhere. Three premotors silent in the
  control stay dynamic.
- **Crossing:** the fixed stage is crossed with G2N-1 at the SEZ depression or alone undepressed,
  with no retuning.

| Model, output stage | G2N-1 effect (seeds called) | Rattle, Zorro | Clavicle, Roundup | Weak Hz | Development read |
|---|---|---|---|---:|---|
| original, dynamic | −0.3 (0) | −2.5, −2.0 | +8.6, +10.4 | 8.3 | clean; minima Clavicle +0.2, dose +2.9; B/S 0.38 |
| original, fixed | +0.6 (0) | −1.0, −1.1 | +12.0, +14.0 | 5.3 | Clavicle +3.8, dose +8.3, B/S 0.29; screen misses |
| undepressed, dynamic | −2.1 (0) | −3.3, −2.2 | +9.4, +9.9 | 13.7 | bitter 3, dose 4, Ir94e weak 6 seeds |
| undepressed, fixed | +2.2 (4 of 18) | −1.6, −1.0 | +12.4, +13.4 | 5.2 | bitter 1, Ir94e strong 1; screen misses |

- **The recovered excitation survives live feedback.** With both stages released, G2N-1 is
  excitatory (+2.2, against +1.2 in replay) and required on 4 seeds, the first anywhere in this
  model.
- **A fixed factor is the wrong physiology for weak input.** The screen loses G2N-1's own
  activation (18 seeds called to 8, MN9 2.9 spikes to 0.5) and part of rattle's (18 to 16), and
  sheds puddle's false call (18 to 4). A briefly recruited premotor transmits its first spikes at
  full resource under depression and at 0.15 to 0.4 under the fixed factor. Weak sugar falls from
  8.3 to 5.3 Hz for the same reason.
- **The fixed stage widens the margins confirmation failed on:** Clavicle's minimum goes from +0.2
  to +3.8 Hz, dose from +2.9 to +8.3, bitter's B/S from 0.38 to 0.29.
- **Reading:** the depression supplies gain for brief, weak input and compression for sustained,
  strong input. A rate-independent factor cannot match both, so the next form must keep transmission
  high at onset and less compressive at sugar's sustained rates.
