The short version. Step 9's method is the best work in the repo, and its verdict is wrong. "The class has no graded rest state" generalizes one specific loop to the whole model. The antennal lobe ignites through 150 cholinergic local neurons whose fast excitation onto each other and onto PNs the fly's physiology says is not nicotinic drive. With that route silenced and unforced sensory neurons treated as terminals, the unchanged class rests the antennal lobe at the fly's rates, fires MN9 under sugar, holds the loom drive above its floor, and passes 14 of 15 gate checks on three seeds at two gains. Nothing in the repo changed. The probe scripts and logs are in C:/Users/skywa/AppData/Local/Temp/learn2fly-review/.

Step 9: agree with the method, not the verdict

What I agree with: the two data fixes, the receptor-route framing, committing every prediction before opening the data, the honest cycle diagnosis, and the identification of the local neuron as the lever. That last sentence in inhibition-by-receptor.md was one query away from the answer.

What the graph says about the lever. Of the 420 antennal-lobe local neurons, 150 are cholinergic on this wiring. Each gets 28% of its input from other cholinergic local neurons and 28% from PNs, and its only inhibition is GABA-A at 2.5 mV of driving force. That is a recurrent excitatory loop with nothing holding it. Step 6 found the same shape in the unclear local neurons and 9a found it in KC-to-KC.

I reran step 9b's own experiment (the lobe alone, fast route, operating.antennal_lobe) with runtime variants, two seeds each. Rest rates in Hz, fractions of the physi

┌─────────────┬──────────────┬──────────────────┬─────────────────────────┬─────────────────────────┬─────────────┐
│    gain     │ control PN / │ eLN silenced PN thresholds spread 30%   │ E_I −70 PN  │
│  fraction   │      LN      │       / LN       │         PN / LN         │         PN / LN         │    / LN     │
├─────────────┼──────────────┼──────────────────┼─────────────────────────┼─────────────────────────┼─────────────┤
│ 1/8         │ 0.3 / 1.3    │ 0.3 / 1.2        │ 0.3 / 1.2               │ 23 / 71                 │ 0.3 / 1.1   │
├─────────────┼──────────────┼──────────────────┼─────────────────────────┼─────────────────────────┼─────────────┤
│ 1/4         │ 48 / 108     │ 1.4 / 2.2        │ 1.3 / 2.7               │ 54 / 113                │ 26 / 89     │
├─────────────┼──────────────┼──────────────────┼─────────────────────────┼─────────────────────────┼─────────────┤
│ 3/8         │ 67 / 136     │ 3.5 / 3.7        │ 2.8 / 4.4               │ 74 / 140                │ 35 / 110    │
├─────────────┼──────────────┼─────────────────────────────────────────┼─────────────┤
│ 1/2         │ 83 / 157     │ 4.9 / 5.3       88 / 160                │ 41 / 127    │
├─────────────┼──────────────┼──────────────────┼─────────────────────────┼─────────────────────────┼─────────────┤
│ 1           │ 121 / 204    │ 8.0 / 10.0       │ 6.7 / 11.2              │ 122 / 205               │ 60 / 170    │
└─────────────┴──────────────┴──────────────────┴─────────────────────────┴─────────────────────────┴─────────────┘

The fly's rest is PN 1 to 5 and LN 2.3 to 4.6. The control reproduces 9b's step. Silencing the cholinergic local neurons, or cutting just their two recurrent routes, gives a graded rest across an eightfold gain range with no noise, adaptation or heterogeneity added. Cutting eLN→PN alone leaves the local neurons igniting on their own at 126 to 187 Hz, so the
eLN→eLN recurrence (250k synapses, 1,668 per c is what drags the PNs along. My own firsthypothesis, threshold heterogeneity, made ignition earlier, and a lower chloride reversal and a 5 ms PN membrane did not help. Class properties are not what was missing.

Are the 150 real? Partly. The classifier is confident on the largest block (lLN1_bc, 30 cells, confidence 0.77 over 2,400 synapses each), 47 of 150 carry a ground-truth acetylcholine label, but 62 of 150 sit under 0.6 confidence and MaleCNS's 36% exceeds Eckstein 2024's own FAFB estimate that 18 to 27% of antennal-lobe local neurons may be cholinergic, with the local-neuron hemilineages flagged there as breaking Dale's law. The physiology of the route is the decisive part. Yaksi and Wilson 2010 found eLN→PN transmission abolished by the shakB gap-junction mutation and unaffected by nicotinic antagonists, eLN→inhibitory-LN transmission cholinergic and stronger, eLN activity saturating with stimulus intensity, and eLNs "always barraged by spontaneous IPSPs." Huang 2010 found reciprocal eLN↔PN and eLN↔eLN excitation through cholinergic synapses and gap junctions. So the loop is real anatomy, its PN limb is electrical, and its gain in the fly is
capped by saturation and tonic inhibition. Theinic conductance, exactly as it read KC→KCbefore Manoim. That licenses a ROUTES entry the way Manoim licensed 9a's, with the eLN→eLN route's constant to be pinned from a recording.

Then the full graph. The repo's static read and gate, cholinergic local neurons silenced, plus every unforced sensory-superclass neuron made a terminal at a negligible 0.01 Hz (11,353 cells). Three seeds for the gate:

┌───────────────┬─────────────────────┬────────────┬───────────────────┬─────────────────┬────────────────────┐
│ gain fraction │   net Hz at rest    │ PN / LN Hz │ KC / ring / DN Hz │ MN9 under sugar │ gate checks passed │
├───────────────┼─────────────────────┼────────────┼───────────────────┼─────────────────┼────────────────────┤
│ 5/16          │ 0.02                │ 1.2 / 2.7  │ 0 / 0 / 0         │ 13 to 16        │ 14 of 15           │
├───────────────┼─────────────────────┼─────────────────────┼────────────────────┤
│ 3/8           │ 0.04                │ 2.0 /  to 59        │ 14 of 15           │
├───────────────┼─────────────────────┼────────────┼───────────────────┼─────────────────┼────────────────────┤
│ 1/2           │ 4.0 (seed-bistable) │ 2.5 / 4.4  │ 0.02 / 3.2 / 12   │ 79              │ 9 of 15            │
├───────────────┼─────────────────────┼────────────┼───────────────────┼─────────────────┼────────────────────┤
│ 3/4           │ 17.9                │ 4.1 /               │ not run            │
└───────────────┴─────────────────────┴────────────┴───────────────────┴─────────────────┴────────────────────┘
                                                                                                                The one failure at 5/16 and 3/8 is weak sugar: firing 57 Hz at 100 Hz, a dose-response miss.Bitter suppression, quiet return, the loom drive at 2.58 mV and the network under 10 Hz all pass. PARAMS at step 8 was red on seven checks; this is one. The sensory terminals mattered at 3/8: without them one seed rested at 5.7 Hz because 3,400 mechanosensory and unknown-sensory afferents, which the resistance rule puts at 45 to 180 GΩ on 24 to 96 input synapses, fired at 70 to 190 Hz from central input and carried about a quarter of the resting network's spikes. A sensory afferent's spikes come from its receptor; central input onto it is modulation, and the class already treats forced cells that way.
                                                                                                                Two honest limits. The withheld Bhandawat tran (monotone, saturating) but stays three to fourtimes too weak at every gain that rests the brneeds the full physiological EPSP while therest of the brain needs a third of it. That is Kazama and Wilson's per-cell invariant again, now localized to one family with a withheld target. And the window closes between 3/8 and 1/2 on the next loop: at 1/2 the hot cells are central-complex columnar types (PFNp_b 160 Hz, PFNa 134, vDelta 90 to 114) and optic-lobe types. The CX has 81% within-class excitatory input on this graph, tover 100k synapses.

The pattern across nine steps, and the plan                                                                              
Every red verdict so far traced to one specific transmission error, never to missing dynamics: the unclear local neurons (step 6), the loom drive (encoder), KC→KC (9a), and now eLN→eLN with the sensory terminals. Four for four. The shape is the same each time: a recurrent cholinergic loop inside a local population, marked as fast excitation by the anatomy, that the fly turns into something else (GABA, muscarinic, electrical and saturating, or a terminal). This is what I think is the "simpler than inscrutable" thing you sensed. The connectome gives the sender's transmitter. The receiver's receptor decides the route, and receptor expression per cell type is already measured in the single-cell atlases (Davie 2018, Croset 2018, Li 2022): nicotinic subunits, mAChR-A and -B, Rdl, GABA-B-R1/2, GluClα, shakB. The missing half is a table  that exists and has not been joined to the grafor it; today it is filled paper by paper.
Ranking the graph's recurrence points at the next loops. Within-class excitatory share of input, classes over 100k synapses: CX 0.81, KC 0.63 (zeroed), cb_intrinsic 0.65, ALLN 0.27 but 985 self synapses per cell. By type, lLN1_bc carries 2,896 within-type excitatory synapses per cell, the most of any central type; the next are FR1 483, PFNv 452, KCg-m 309, PEN 270 to 280, EPG 250. In the fly the CX loould be active at rest in a few EPGs, held byDelta7. PFNs at 160 Hz are not that.

What I would change in to-do.md:                                                                                        
- Replace "Next" with a loop audit. Rank recurrent excitatory loops by within-group synapses per cell times the rule's resistance, and treat each as a route question with a paper beside it. First the eLN routes with Yaksi and Wilson and Huang, and sensory afferents as terminals at recorded rates or silent. Then the CX columnar loop against Turner-Evans 2017's resting bump. Then rerun 9c's static read and the gate. I would expect a green gate near 3/8 within days, with the weak-sugar dose the remaining miss.
- Build routes from data. A build_routes.py joining the atlas's receptor complement per cell type to the graph's postsynaptic side, giving each family pair a route prior. The MaleCNS synapse positions split compartments where expression alone cannot (KC calyx nicotinic against axonal mAChR-B; APL).
- Then the controller as designed, on a landscape that now grades: between 3/8 and 3/4 the network goes 0.04, 4.0, 17.9, 25 Hz, PN 2.0 to 7.0, LN 3.3 to 7.9, ring 0 to 17. The recorded families want different gains (LN near 3/8, ring near 1/2, PN near 3/4), which is precisely a per-8k unrecorded neurons at silent-unless-driven,not the recorded median. Most central neurons in a resting fly are near silent, and a 3.45 Hz target puts the bulk at the ignition edge by construction.                                                                                    - Adaptation and noise only when a current-steh are real biology, but added now they wouldhold the eLN loop under the cap the way depression did in 7c, a rescue that hides the route error.
- Pull gap junctions forward with the antennal lobe as the first site, not the GF output. The eLN→PN limb is shakB.
- Step 10 now, in parallel, unchanged in aim. It does not wait on the brain resting.

The two goals and the recipe

On goal 2 I agree with your intuition and would sharpen it. The learning recipe is small and it is largely known in     outline: a fixed sparse expansion with inhibit), a single plastic layer with a localthree-factor rule carrying a one-second eligibvity (KC→MBON, cAMP, DopR1 against DopR2),compartments as parallel memories with different rates and decays (Aso and Rubin), active forgetting under tonic dopamine, and MBON→DAN feedback that turns dopamine into a prediction error. One-shot comes from the sparse code and a large update on the few active synapses gated by "now." Continual comes from a code that does not drift, forgetting that is slow and active, and consolidation across compartments. fixed part and the step-10 text already namesall five ingredients. Evolution built this architecture three times, and the convergence is your evidence that the recipe is short.                                                                                                                 
Two additions to step 10. First, test the ingredients, not just the outcome: the odour-preserving PN→KC shuffle and a dense-code variant with APL off should each lose the learn-A-then-B result if sparsity is doing the work. Second, make interference against representation overlap the primary target (Lin 2014), since that is the mechanism that separates one-shot from catastrophic.

Where I would push back on the evolutionary argument: the fly's recipe splits into two things the project has been treating as one. The machinery for a recurrent network to sit at a graded operating point (a dozen route types, inhibitory interneurons wherever the anatomy shows a loop solved before learning and in every nervous
system. That is where steps 8 and 9 stalled, aa-join problem, not a search problem. Thelearning architecture is the other thing, and it is where the open science is. Carbon has no advantage here that I can name. The parts the model lacks are tables, not mysteries.

Asides and flags, off the main line:

- by_family applies table rows in dict order and later rows overwrite. A superclass row added after the ORN class row    silently rewrites the ORN rate. This bit me ap for the terminals change.
- print_static's return column reads minus the net rate at censored gains because a censored trial contributes zero.
- 9b's PN rate pools the 209 GABAergic PNs with the 469 cholinergic ones. Worth splitting, and the gate should print eLN, GABA-LN and glutamate-LN rates separately.
- The gate's unforced denominator falls from 161k to 150k when sensory cells become terminals. Print it.
- My PN tau_m probe was not clean: the physiological gain was computed at 20 ms, so the 5 ms run was effectively at higher gain.                                                                                                                - The eLN silencing is a stress test that locaogical fix. The fix is a route constant for  eLN→eLN and eLN→PN pinned from Huang or Yaksling, tested on the lobe alone first as 9b did.

Probe files: probe_lobe.py, probe_lobe2.py, probe_static_eln.py, probe_transform_eln.py, probe_next_loop.py, probe_gate_eln.py, probe_gate_eln_terminals.py, each with a .log. All runs were f32 GPU, two or three seeds, no nulls. This finding belongs in TRAPS.md and a handoffs asked.

Sources: Eckstein et al. 2024, Cell (PMC) (https://pmc.ncbi.nlm.nih.gov/articles/PMC11106717/), Yaksi and Wilson 2010,
Neuron (PMC) (https://pmc.ncbi.nlm.nih.gov/artal. 2010, Neuron(https://www.sciencedirect.com/science/article/pii/S0896627310006355), Shang et al. 2007, Cell (https://www.cell.com/fulltext/S0092-8674(07)00056-6), Nagel and Wilson 2016, J Neurosci (PMC) (https://pmc.ncbi.nlm.nih.gov/articles/PMC4829653/), Schlegel et al. 2021, eLife (https://elifesciences.org/articles/66018), Seki et al. 2010, J Neurophysiol (https://journals.physiology.org/doi/full/10.1152/jn.00249.2010), nonspiking LNs, eNeuro 2022 (https://www.eneuro.org/content/10/1/ENEURO.0109-22.2022).
