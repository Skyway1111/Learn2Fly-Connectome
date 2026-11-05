# Research assets

The catalog groups source papers, figures, digitizers, derived targets, and run records by topic.
Paths remain relative to the repository root. `data/` is local and ignored by Git.
The complete [inventory](inventory.tsv) records every retained artifact path, role, and byte count.
SHA-256 values cover figures, small source PDFs, morphology, and scripts under 20 MB.
Large datasets are cataloged without an extra full-file read. Byte counts describe this snapshot.

## Topic catalogs

| Topic | Assets | Catalog |
|---|---:|---|
| anatomy | 38 | [Files](anatomy.md) |
| mushroom-body | 303 | [Files](mushroom-body.md) |
| olfaction | 7 | [Files](olfaction.md) |
| olfaction-circuits | 303 | [Part 1](olfaction-circuits-1.md), [Part 2](olfaction-circuits-2.md) |
| olfaction-synapses | 153 | [Files](olfaction-synapses.md) |
| simulation | 47 | [Files](simulation.md) |
| validation | 146 | [Files](validation.md) |
| vision | 38 | [Files](vision.md) |

## Result bundles

`bundles/<label>.json` is a headline result's manifest: each file's SHA-256 under the ignored
`data/`, the identity and rule lines its log printed, the seed count and the environment.
`bundles/<label>/` holds a byte-for-byte copy of every file at most 256 KB and the working
tree's patch when the sources were dirty, so the result outlives a rebuild under `data/`.
`python -m learn2fly.core.model_identity --bundle <label> <files...>` writes both, `--check <label>`
recomputes every digest, and `--archive <label>` copies an older bundle's intact files
([evidence](../methods/evidence.md#identity-and-experimental-frame)).

## Maintained builders

| Script | Source | Output location |
|---|---|---|
| [learn2fly/build/build_graph.py](../../learn2fly/build/build_graph.py) | MaleCNS and FlyWire source tables | [data/malecns-v1.0](../../data/malecns-v1.0) |
| [learn2fly/build/build_heldout.py](../../learn2fly/build/build_heldout.py) | Shiu supplementary tables and split-GAL4 mapping | [data/shiu-2024](../../data/shiu-2024) |
| [learn2fly/build/build_shiu2022_calcium.py](../../learn2fly/build/build_shiu2022_calcium.py) | Shiu, Sterne 2022 Fig 3 calcium areas, development types only | `data/shiu-2022/calcium-dev.parquet` |
| [learn2fly/build/build_grn_modality.py](../../learn2fly/build/build_grn_modality.py) | LB3 sugar and water cells by output fingerprint against Shiu's labelled FlyWire GRNs | `data/malecns-v1.0/grn-modality.parquet` |
| [learn2fly/build/build_shiu2022.py](../../learn2fly/build/build_shiu2022.py) | Shiu, Sterne 2022 (eLife 79887) behaviour source data: extension counts per genotype, panel, light intensity and feeding state (`per-counts.parquet`); three header digit typos read against the key resources table; Fig 1D's SS43877 pair is a probable column swap, excluded by the [joint model](../validation/joint-model.md#procedure) | [data/shiu-2022](../../data/shiu-2022) |
| [learn2fly/build/build_modulatory_roi.py](../../learn2fly/build/build_modulatory_roi.py) | Every synapse from a dopamine, serotonin or octopamine sender by target and postsynaptic neuropil, from the MaleCNS synapse table: the joint model's modulation territory | `data/malecns-v1.0/modulatory-by-roi.parquet` |
| [learn2fly/build/build_waveform.py](../../learn2fly/build/build_waveform.py) | Ache voltage and stimulus figure panels | [data/ache-2019](../../data/ache-2019) |
| [learn2fly/build/build_propagation.py](../../learn2fly/build/build_propagation.py) | Franconville OSF pair and drug tables | [data/franconville-2018](../../data/franconville-2018) |
| [learn2fly/build/build_kenyon.py](../../learn2fly/build/build_kenyon.py) | Inada text and figure measurements | [data/inada-2017](../../data/inada-2017) |
| [learn2fly/build/build_mb_synapses.py](../../learn2fly/build/build_mb_synapses.py) | MaleCNS traced synaptic neuropil contacts | [data/malecns-v1.0](../../data/malecns-v1.0) |
| [learn2fly/build/build_spontaneous.py](../../learn2fly/build/build_spontaneous.py) | Dweck ORN bars, Hallem rates, Munch mappings | [data/spontaneous.parquet](../../data/spontaneous.parquet) |
| [learn2fly/build/build_nagel.py](../../learn2fly/build/build_nagel.py) | Nagel fast/slow excitatory charge panels | [data/nagel-2015](../../data/nagel-2015) |
| [learn2fly/build/build_receptors.py](../../learn2fly/build/build_receptors.py) | Wilson-Laurent and Inada inhibitory response panels | [data/receptors](../../data/receptors) |
| [learn2fly/build/build_routes.py](../../learn2fly/build/build_routes.py) | Davie and Ozel receptor-expression atlases | [data/routes](../../data/routes) |
| [learn2fly/build/build_odour.py](../../learn2fly/build/build_odour.py) | DoOR odor rates and receptor/glomerulus mapping | [data/hallem-2006](../../data/hallem-2006) |
| [learn2fly/build/build_bhandawat.py](../../learn2fly/build/build_bhandawat.py) | Bhandawat ORN-to-PN transform panels | [data/bhandawat-2007](../../data/bhandawat-2007) |
| [learn2fly/build/build_trains.py](../../learn2fly/build/build_trains.py) | Kazama 2008 Fig 8D, 8G, 9B, 9C, 9D and S8, and Kazama 2009 Fig 5a, 5c and Supplementary Fig 2a, the vector panels at the PDF's coordinates and Fig 9B's currents by colour | [data/kazama-2008](../../data/kazama-2008) |
| [learn2fly/build/build_kazama.py](../../learn2fly/build/build_kazama.py) | Kazama synaptic, train and Fig 8 raster panels, and Gouwens resting-voltage and Fig 1C holding-current panels | [data/kazama-2008](../../data/kazama-2008) |
| [learn2fly/build/build_handler.py](../../learn2fly/build/build_handler.py) | Handler timing, messenger, receptor and behaviour panels, and Fig S3A's explant traces from the supplement's rendered page | [data/handler-2019](../../data/handler-2019) |
| [learn2fly/build/build_vrontou.py](../../learn2fly/build/build_vrontou.py) | Vrontou Figure 4 PPL1 rate traces and baselines | [data/vrontou-2021](../../data/vrontou-2021) |
| [learn2fly/build/build_huang.py](../../learn2fly/build/build_huang.py) | [Huang 2024 Fig 1 author traces](https://zenodo.org/records/10998457), 1,520 trials across 11 neuron types | [data/huang-2024](../../data/huang-2024) |
| [learn2fly/build/build_hige.py](../../learn2fly/build/build_hige.py) | Hige Fig S2 spikes per light pulse and the burst's extent, from the supplement PDF; Figs 4E and 4H paired spike and charge ratios, from the paper | [data/hige-2015](../../data/hige-2015) |
| [learn2fly/build/build_hallem.py](../../learn2fly/build/build_hallem.py) | Hallem Table S2's dose series and Table S1's screen, tabulated from Cell's supplement PDF, with the dose model fitted on them and its overlay | [data/hallem-2006](../../data/hallem-2006) |

## Additional source interfaces

- Currier visual responses: [data](https://datadryad.org/dataset/doi:10.5061/dryad.pg4f4qs1j) and [code](https://github.com/tacbox3/CurrierClandinin).
- Franconville experiment mapping: [interactive results](https://romainfr.github.io/CX-Functional-Website/).
- Dallmann proprioception: [data](https://datadryad.org/dataset/doi:10.5061/dryad.gqnk98t16).

## Reproduction and evidence

- [Verification commands](../../docs/simulation/verification.md) specifies builder checks and benchmark runs.
- [Source locations and licenses](../data/connectomes.md) records releases and acquisition URLs.
- [Acquisition findings](../data/acquisition.md) records source-access and supplement identification issues.
- [Digitization findings](../data/digitization.md) records scale, event detection, and observation semantics.
- [Evidence conventions](../methods/evidence.md) distinguishes source observations, model outputs, and hypotheses.

No source image or historical model output is edited to manufacture agreement. Corrected arithmetic and
interpretations appear in the topic records. Rebuilding targets can change the development data and requires
the corresponding source checks. Generated artifacts should retain the exact producing script and inputs.
