# The fly's redundancy against the model's

Matthew's reading, 2026-11-04: when every correction moves the failing row, the model is
incomplete. This topic tests the model against the fly's own robustness rather than the contract's
rows. After [the SEZ depression's side effect](feeding-depression.md). Logs are in `data/solver/`;
every seed here is a development seed.

**The fly** (Shiu, Sterne et al. 2022, eLife 79887; GtACR1 acute silencing; observation).
- At 50 mM sucrose in food-deprived flies, silencing six of the seven second-order neurons that
  elicit extension reduces it. At 100 mM only Rattle and Usnea do. Silencing never abolishes it:
  "partial redundancy".
- Silencing single third-order or premotor neurons "does not influence PER to 50 mM sucrose",
  "consistent with multiple pathways to proboscis motor neurons".
- The second-order neurons are "a local, interconnected network" with "multiple routes between sugar
  GRNs and MN9". G2N-1, Zorro and FMIn connect directly to premotor neurons.
- **Protocol note:** the required labels are at 50 mM, and Shiu's own model tested silencing at
  50 Hz sugar (Supp Table 2, column 6). The contract's required row uses 100 Hz
  ([held-out](heldout.md)) and records no reason. A change would be a contract decision.

**The model against it** (`fly-signatures.log`; the frozen `feeding-pair` and `feeding-out` at
GNG117 drive 0; seeds 87 to 104; median silenced/control MN9 ratio, seeds called at 0.8 or less).

| Silenced at 50 Hz sugar (synapses onto MN9) | feeding-pair | feeding-out, drive 0 |
|---|---|---|
| DNge062 (556) | 1.00 (0) | 1.00 (0) |
| GNG120 (443) | 0.72 (14) | 0.65 (15) |
| GNG117 (413) | 0.84 (6) | 0.93 (6) |
| GNG108, Roundup (381) | 0.63 (17) | 0.50 (18) |
| GNG234 (362) | 0.80 (11) | 0.80 (9) |
| DNge080 (219), GNG654 (153), DNge059, GNG142, smaller | 0.95 to 1.05 (0 to 3) | 0.97 to 1.06 (0 to 3) |

- **Concentrated functional dependence at the premotor layer** (some redundancy remains): MN9's sugar drive rests on about four premotors. The
  largest anatomical premotor, DNge062 (about a fifth of the excitatory premotor synapses onto
  MN9), contributes nothing, as do DNge080, GNG654 and others.
- **Concentration dependence, partly the fly's way:**
  - at 20 Hz, G2N-1 (10 and 9 seeds), Zorro (12, 13), FMIn (3, 6) and Clavicle (6, 9) are called;
  - at 100 Hz only Clavicle and Roundup are;
  - Rattle and Usnea, the two the fly requires at both concentrations, are required at none, and
    Usnea is net suppressive.
- **Reading:** the model's sugar drive fails to reach most of MN9's premotor population. Whether
  those premotors lack gustatory input, sit far from threshold (DNge cells carry the fitted +11 mV
  descending threshold) or are inhibited is read next.

**Why most premotors stay silent** (`premotor-recruitment.log`; `feeding-pair`, sugar 50 Hz, seeds 87
to 104; each of the 20 excitatory premotor cells; distances to threshold over 250 to 800 ms).

| Group | Rest gap | Under sugar | Input from the second-order sugar types | What sets it |
|---|---:|---|---|---|
| central GNG premotors (GNG108, 120, 117, 234, 513, 134, 159, 537) | 0.9 mV | 10 to 36 Hz; 99th percentile within 0.1 to 0.6 mV | often none: GNG234 +1, GNG117 0, GNG513 +1, yet 10 to 17 Hz | knobs: premotor drive +8.44, premotor threshold −4, central drive, SEZ threshold −1.5 |
| DNge premotors (DNge062 ×2, DNge080 ×2, DNge059) | 17.2 mV | 0 Hz; 99th percentile 4 to 7 mV short | DNge059 +226, DNge080 +93 and +95, DNge062 +67 and +51 | the descending threshold +11.1 mV; inhibition −1,000 to −5,000 synapses |

- **The fitted operating point:** a few central premotors held just below threshold by tonic knobs,
  firing under sugar largely through their own recurrence (the GNG117 pair, GNG234). Their direct
  gustatory input is small.
- The premotors that do receive second-order input, the DNge cells, are held off by the
  descending threshold. The second-order neurons' outputs sit under the SEZ depression.
- **Reading:** the fit compensated for weak relay transmission by making a few premotors tonically
  excitable. That architecture is hub-dependent and has no redundancy; the fly's appears to recruit
  many premotors from strong second-order input (hypothesis).
- GNG654 crosses threshold at its 99th percentile without spiking: it is a forced sensory terminal
  (`unknown_sensory`), which by design cannot spike intrinsically. A boundary assumption, not a
  circuit finding (Astra).

**The preparation states** (Shiu, Sterne et al. 2022; observation). The fly's assays come from
different states, and the model reads them all at one operating point.

| Assay | State |
|---|---|
| required (Fig 1E) | food-deprived: "wet-starved with 0.4 mM retinal in water for 24 hr" |
| activation, second- and third-order (Figs 1D, 2D) | not stated |
| the screen ([held-out](heldout.md)) | 48 h on retinal food, no stated deprivation |
| Ir94e | water-satiated |

- Hunger raises extension to activating the sugar GRNs, G2N-1 and Clavicle (Fig 4C, D). MN9 and the
  other tested classes are unchanged: MN9 "elicited the same proboscis extension rate in
  food-deprived and fed flies".
- The authors conclude that "sensory neurons increase detection sensitivity and second-order
  neurons amplify pathway activation". The direction is sourced; no magnitude is.
- **Reading:** the required labels come from a hungry state that amplifies the G2N-1 and Clavicle
  pathways. G2N-1 is the one required miss this model adds ([the required circuit](feeding-required.md)).
  The labels may need the state they were measured in, not one fixed operating point (Astra's
  alternative to a missing stabilizer). A sourced direction does not license a free gain.

**The compensation factorial** (`compensation-factorial.log`; Astra's design). Frozen `feeding-pair`,
original output stage, seeds 87 to 92. A: premotor drive +8.4375 and threshold −4.0 current, or
both 0. B: descending threshold +11.11 or the `feeding()` start, +4.25. C: SEZ cholinergic
depression 0.3875 or 0. Every other knob is fixed. MN9 spikes over 250 to 800 ms; return is MN9
at 1.7 to 2.0 s of the 2 s trial, sugar 200 to 700 ms.

| A | B | C | MN9 weak / strong | Return | Premotors active, weak / strong | DNge premotors, strong | Top-2 share, strong |
|---|---|---|---|---:|---|---|---:|
| current | 11.11 | on (frozen) | 9.3 / 22.2 | 0 | 11 / 12 | silent | 0.38 |
| current | 11.11 | off | 110 / 220 | 88 | 15 / 17 | 109 to 124 Hz | 0.35 |
| current | 4.25 | off | 177 / 236 | 101 | 17 / 17 | 155 to 162 Hz | 0.30 |
| removed | 11.11 or 4.25 | on | 0 / 1 to 2 | 0 | 0 / 2 | silent | 0.8 to 0.9 |
| removed | 11.11 | off | 0 / 109 | 0 | 1 / 13 | 10 to 52 Hz | 0.60 |
| removed | 4.25 | off | 0.3 / 155 | 15 | 1 / 13 | 103 to 124 Hz | 0.54 |

- No arm crossed the ignition bound, and every blank stayed silent.
- **With depression on,** the second-order outputs cannot drive the premotors; the offsets supply
  their excitability.
- **With the offsets and without depression,** activity persists after sugar ends: the premotor
  recurrence latches.
- **Without both,** the network is stable at the fitted descending threshold and recruits 13
  premotors, every DNge among them, at strong sugar. Its response is a switch: none at weak sugar,
  109 at strong.
- **Reading:** the compensations turn a steep recurrent switch into a graded, low-gain response by
  weakening relay transmission and tonically exciting a few premotors. The fly's response is graded
  across concentration and redundant across premotors. What grades a broadly recruited network's
  output is the open question.

**Input-output and onset** (`io-curve.log`; seeds 87 to 92; the uncompensated arm has premotor
offsets 0, descending threshold 11.11 and depression off).

| Sugar Hz | 10 | 20 | 35 | 50 | 70 | 100 |
|---|---:|---:|---:|---:|---:|---:|
| frozen MN9 | 6.3 | 9.3 | 16.7 | 18.2 | 23.2 | 22.2 |
| uncompensated MN9 | 0 | 0 | 14.7 | 41.7 | 78.7 | 109.2 |

- **Frozen:** graded but compressed, saturating by 50 to 70 Hz. At 100 Hz MN9 bursts at onset
  (3.7 spikes per 25 ms bin) and settles near 0.8, the depression's adaptation. Central premotors
  first spike 16 to 26 ms after onset.
- **Uncompensated:** threshold-linear, silent below about 30 Hz, with no onset transient and a
  steady sustained rate. Premotors ramp in over about 75 ms, the DNge cells by 53 to 65 ms. No
  runaway and no latch.
- **Reading:** without the compensations the network is stable, with a high recruitment threshold
  and a high gain. The compensations buy a low threshold by giving up gain and distribution. The
  fly modulates exactly that threshold by state: hunger raises sensitivity at the GRNs and
  amplifies G2N-1 and Clavicle (above).

**The arm with premotor offsets removed and SEZ depression off, read fully**
(`offsets-off-sentinel.log`; knobs 3, 9 and 7 at 0, every other knob frozen, the descending
threshold still fitted; seeds 87 to 104; sugar rates are commanded receptor rates, not sucrose
concentrations).
- **Contract rows, against the frozen identity** (the screen under the current 50 Hz prescribed-spike
  activation, whose relation to Chrimson-driven rates is uncalibrated):
  - sugar MN9 101 against 19.5 Hz;
  - weak sugar 0 (fails), bitter's margin fails on some seeds;
  - the screen 0.610 against 0.829: single-type activations of FMIn, G2N-1, rattle, Bract,
    Clavicle and Fdg no longer reach MN9, while puddle's and trumpet's false calls vanish;
  - Ir94e 0.5, its weak control silent;
  - rest, loom, grooming and return hold.
- **The required panel** (median ratio, seeds called):

  | Type (fly) | 50 Hz | 100 Hz |
  |---|---|---|
  | Clavicle (req) | 0.40 (18) | 0.60 (18) |
  | G2N-1 (req) | 0.70 (15) | 0.84 (4) |
  | FMIn (req) | 0.75 (12) | 0.92 (0) |
  | Zorro (req) | 0.91 (3) | 1.10 (0) |
  | Rattle, Usnea (req) | 1.14, 1.34 (0) | 1.07, 1.02 (0) |
  | Roundup (not) | 0.11 (18) | 0.16 (18) |

  Three fly-required types are called on most seeds at 50 Hz and fewer at 100 Hz: the fly's
  direction.
- **Silencing single premotors at 50 Hz:** GNG108 (Roundup) 0.11 on every seed; every other type
  0.90 to 1.02. Thirteen premotors fire, yet the response passes through one.
- **Reading:** GNG108 is the gateway in every arm read here (frozen 0.50 to 0.63, this arm 0.11),
  where the fly does not require Roundup. Shiu's own FlyWire model also calls it required (0.67): a
  shared failure argues against one uniquely responsible knob, though dynamics set its magnitude
  (0.67 against 0.11), and mapping, stimulation and readout remain shared candidates. In MaleCNS GNG108 takes the most second-order input
  (+291 and +261, relays +106). GNG120, DNge059 and DNge080 also take substantial second-order input
  but do not carry the response without it.

**Roundup: ordering and output** (`roundup-ordering.log`; Astra's design; 50 Hz commanded sugar,
seeds 87 to 104).
- **Ordering.** MN9's residual count (250 to 800 ms) after silencing, median and range:

  | Silenced | Offsets removed, depression off | Frozen |
  |---|---|---|
  | none | 44.5 (28 to 54) | 18.5 (15 to 22) |
  | Roundup (fly: not required) | 5.0 (0 to 10) | 11.0 (6 to 16) |
  | Clavicle (required) | 18.5 (13 to 29) | 15.0 (12 to 19) |
  | G2N-1 (required) | 28.5 (23 to 39) | 19.0 (13 to 23) |
  | FMIn (required) | 32.5 (26 to 45) | 18.0 (13 to 26) |

  Roundup leaves less than each required type on 18 of 18 paired seeds in the first arm, and on 16
  to 18 in the frozen one. It also ranks worst on first-spike latency (166 against 100 to 112 ms)
  and on peak 50 ms count. No monotone readout of MN9's output can make Roundup unnecessary while
  the others stay necessary: the ordering is inverted, not ambiguous.
- **Its outputs, each cut** (MN9 spikes):

  | Arm | Intact | Roundup → MN9 cut | Roundup → rest cut | Both |
  |---|---:|---:|---:|---:|
  | offsets removed, depression off | 43.7 | 11.1 | 37.7 | 4.9 |
  | frozen | 18.3 | 12.7 | 16.8 | 11.3 |

  No interaction is detected. Roundup recruits the other premotors (cutting its other outputs
  lowers their synapse × spike output onto MN9 by 43% in the first arm), but MN9 depends mainly on
  Roundup's direct 381 synapses, firing near 53 Hz per cell there.
- **Reading:** Roundup is a direct motor bottleneck because it is the most strongly sugar-driven
  premotor. The anatomically larger premotors stay under-recruited: DNge062 has 556 synapses onto
  MN9 under the descending threshold, GNG120 has 443. The fly's indifference to Roundup implies
  comparable drive through other premotors (hypothesis).

**The descending threshold, scanned** (`descending-scan.log`; the arm with premotor offsets removed
and SEZ depression off; seeds 87 to 104). MN9-projecting descending cells were declared before any
outcome: descending superclass, 20 or more net synapses onto MN9 (DNge062 ×2, DNge080 ×2,
DNge059).

| Threshold, mV | 11.11 | 8 | 6 | 4.25 |
|---|---:|---:|---:|---:|
| projecting DN output onto MN9, synapse × spikes | 775 | 6,134 | 13,814 | 22,856 |
| control MN9, 50 Hz | 43.7 | 56.3 | 73.7 | 92.9 |
| Roundup's residual (ratio) | 4.9 (0.11) | 15.9 (0.29) | 23.8 (0.33) | 33.0 (0.34) |
| Roundup leaves more than Clavicle / G2N-1 / FMIn, of 18 | 0 / 0 / 0 | 5 / 0 / 0 | 15 / 1 / 0 | 14 / 1 / 0 |
| DNge080 silenced (ratio) | 0.96 | 0.79 | 0.67 | 0.59 |
| weak MN9 | 0 | 0.1 | 0.1 | 0.1 |
| bitter violations, of 18 | 2 | 1 | 13 | 18 |
| MN9 at 2 to 3 s | 0 | 2.1 | 32 | 49 |

- **The benefit.** DNge062 becomes MN9's largest driver, and the ordering partly corrects: Roundup
  leaves more than Clavicle but still less than G2N-1 and FMIn. Upstream silencing stays
  effective.
- **The cost.** DNge080 becomes individually necessary, weak sugar never recruits, and bitter's
  selectivity collapses at 6 mV and below.
- **Collateral.** At 6 mV and below an abdominal VNC population (MNad17, INXXX409) fires above
  300 Hz late. PRW006, PRW039 and DH44 fire near 200 Hz late at every threshold, a sugar-triggered
  latch the compensations had held ([scoped baseline](feeding-scoped.md)). The scope factorial at 6 mV follows.

**The descending scope factorial** (`descending-scope.log`; 6 mV, a 5.11 mV change in every arm; the
arm with premotor offsets removed and SEZ depression off).

| Lowered | Control MN9 | Roundup ratio | Roundup more than Clavicle / G2N-1 / FMIn | Projecting DN output | Bitter violations | MN9 at 2 to 3 s | Late runaway |
|---|---:|---:|---|---:|---:|---:|---|
| neither | 43.7 | 0.11 | 0 / 0 / 0 | 775 | 2 | 0 | none |
| projecting only | 75.5 | 0.36 | 16 / 1 / 1 | 14,724 | 10 | 9.4 | none |
| rest only | 42.4 | 0.13 | 0 / 0 / 0 | 635 | 10 | 14.6 | VNC, 324 Hz |
| both | 73.7 | 0.33 | 15 / 1 / 0 | 13,814 | 13 | 31.9 | VNC |

- **The benefit** belongs to the five MN9-projecting descending cells.
- **The VNC runaway** belongs to the other descending neurons: on them the fitted +11 mV prevents
  it.
- **Projecting only** still fails bitter on 10 seeds, DNge080 becomes individually necessary (0.64),
  and weak sugar never recruits.

**Where bitter's veto falls short** (`dn-bitter.log`; projecting only; sugar 100 Hz against
sugar + bitter).
- The DNge premotors fall from 89 to 113 Hz to 20 to 38 under bitter, through Scapula (GNG087),
  GNG054 and GNG592 (up to 421 inhibitory synapses per cell).
- MN9 keeps 72 of 141 Hz from Roundup, down only from 138 and 144 to 76 and 84 Hz (176 and 247
  inhibitory synapses), and GNG537, from 125 to 114 Hz (21).
- **Reading:** the new route is vetoed. Bitter's veto is incomplete on two central premotors, and
  with depression off MN9's gain is high enough that their residual drive holds the ratio at its
  0.5 margin.
