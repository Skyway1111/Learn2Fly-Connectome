# Connectome and recording sources

Verified 2026-09-11. Every URL below answered HTTP 200 to `curl -sI` unless marked **unverified**.
The files needed for a neuron table plus edge table sit on public GCS buckets and Zenodo. No gsutil, gcloud, or token is needed.
Local tooling: `pyarrow 25.0.1`, `pandas 3.0.1`, curl.

## 1. MaleCNS v1.0 (Janelia FlyEM, male brain plus VNC)

| Field | Value |
|---|---|
| Project | https://male-cns.janelia.org/ , https://www.janelia.org/project-team/flyem/male-cns-connectome |
| Download page | https://male-cns.janelia.org/download/ |
| Paper | Cell, 2026-09-03, "Sexual dimorphism in the complete Drosophila male central nervous system connectome", doi:10.1016/j.cell.2026.08.015 |
| Preprint | https://www.biorxiv.org/content/10.1101/2025.10.09.680999v2 |
| neuPrint | server `neuprint.janelia.org`, dataset `male-cns:v1.0`. Confirmed in `/api/dbmeta/datasets`, which also lists `male-cns:v0.9` |
| Release | v1.0 on 2026-06-08, v0.9 on 2025-10-03 |
| Scale | 166,700 retained neurons, 165,122 rows with status Traced, 25.6M directed edges (doomfly count) |
| License | CC-BY 4.0 |
| Auth | GCS files: none. neuPrint API: free account plus token in env `NEUPRINT_APPLICATION_CREDENTIALS` |

Base URL `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/`, bucket path `gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/`.
The JSON API listing holds exactly these 11 objects.

| File | Bytes | Contents |
|---|---|---|
| body-annotations-male-cns-v1.0-minconf-0.5.feather | 14,483,314 | 211,577 rows, neuron table. Columns: bodyId, type, instance, superclass, class, subclass, status, statusLabel, somaSide, rootSide, flywireType, hemibrainType, mancType, fruDsx, dimorphism, somaLocation, more |
| body-neurotransmitters-male-cns-v1.0.feather | 43,282,834 | per-body aggregated NT predictions |
| body-stats-male-cns-v1.0-minconf-0.5.feather | 778,062,826 | synapse counts for all segments |
| connectome-weights-male-cns-v1.0-minconf-0.5.feather | 1,051,241,946 | **edge list**, all segments. Columns: body_pre int64, body_post int64, weight int64 |
| connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather | 508,025,642 | edge list restricted to Traced bodies |
| connectome-weights-male-cns-v1.0-minconf-0.5-significant-only.feather | 502,169,298 | edge list restricted to significant bodies |
| syn-partners-male-cns-v1.0-minconf-0.5.feather | 6,777,179,098 | per-synapse partner pairs, body IDs, neuropil. Variants -traced-only and -significant-only are 2.97 GB each |
| syn-points-male-cns-v1.0-minconf-0.5.feather | 13,061,489,098 | pre and post synapse xyz, body ID, ROIs |
| tbar-neurotransmitters-male-cns-v1.0.feather | 2,651,680,218 | per-T-bar NT probabilities |

Large optional database exports: `gs://flyem-male-cns/v1.0/database/neo4j` is a 251.8 GB neo4j 4.4.16 dump and `gs://flyem-male-cns/v1.0/database/neuprint-inputs` is 194 GB of loader CSVs. Their combined size exceeds 400 GB.

Codex mirror, anonymous: `https://storage.googleapis.com/flywire-data/codex/data/mcns/1.0/` holds `neurons.csv.gz` (2.3 MB) and `connections_princeton.csv.gz` (45 MB, columns pre_root_id, post_root_id, neuropil, syn_count, nt_type, one row per pair per neuropil). Use the Janelia bucket as the source of record.

Value counts read from the annotations feather. status: Traced 165,122, Orphan 15,925, Glia 11,864, Unimportant 10,751, Assign 1,832, Anchor 611. superclass: ol_intrinsic 89,403, cb_intrinsic 32,164, vnc_intrinsic 13,161, visual_projection 9,201, null 44,877.

Minimal download, 1.1 GB:
```sh
B=https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome
mkdir -p data/malecns-v1.0 && cd data/malecns-v1.0
curl -LO $B/body-annotations-male-cns-v1.0-minconf-0.5.feather
curl -LO $B/body-neurotransmitters-male-cns-v1.0.feather
curl -LO $B/connectome-weights-male-cns-v1.0-minconf-0.5.feather   # or the -traced-only variant, 508 MB
```
```python
import pyarrow.feather as f
nodes = f.read_table("body-annotations-male-cns-v1.0-minconf-0.5.feather").to_pandas()
edges = f.read_table("connectome-weights-male-cns-v1.0-minconf-0.5.feather").to_pandas()  # body_pre, body_post, weight
keep = set(nodes.loc[nodes.status == "Traced", "bodyId"])   # doomfly keeps superclass.notna() and status != "Glia" instead
edges = edges[edges.body_pre.isin(keep) & edges.body_post.isin(keep)]
```

neuprint-python pulls the same data, needs a token, and is slower:
```python
from neuprint import Client, NeuronCriteria as NC, fetch_neurons, fetch_adjacencies
c = Client("neuprint.janelia.org", dataset="male-cns:v1.0", token=TOKEN)   # or set NEUPRINT_APPLICATION_CREDENTIALS
neurons, _ = fetch_neurons(NC(status="Traced"), client=c)
neuron_df, conn_df = fetch_adjacencies(NC(status="Traced"), NC(status="Traced"), min_total_weight=1,
                                       export_dir="malecns_adj", batch_size=200, client=c)  # writes CSVs
```

## 2. FlyWire FAFB v783 (female brain, Dorkenwald et al. Nature 2024)

| Field | Value |
|---|---|
| Codex | https://codex.flywire.ai . The download app at https://codex.flywire.ai/api/download requires Google sign-in |
| Backing bucket | `gs://flywire-data/codex/data/fafb/783/`, served anonymously at `https://storage.googleapis.com/flywire-data/codex/data/fafb/783/`. Listing works |
| Zenodo | https://zenodo.org/records/10676866 "FlyWire Whole-brain Connectome Connectivity Data" v783, CC BY 4.0, open |
| Annotations | https://github.com/flyconnectome/flywire_annotations (Schlegel et al. 2024), TSV in repo, materialization 783 |
| Paper | https://www.nature.com/articles/s41586-024-07558-y , CC BY 4.0. A connection is 5 or more synapses |
| Scale | 139,255 proofread neurons, 3.73M connections at 5 or more synapses, about 50M synapses |
| License | CC BY 4.0 on Zenodo and the paper. Codex asks for citation of Dorkenwald 2024 and Schlegel 2024 |
| Auth | GCS bucket and Zenodo: none. Codex UI: Google login |

| File | URL | Bytes | Contents |
|---|---|---|---|
| neurons.csv.gz | base/neurons.csv.gz | 1,679,884 | root_id, group, nt_type, nt_type_score, da_avg, ser_avg, gaba_avg, glut_avg, ach_avg, oct_avg |
| classification.csv.gz | base/classification.csv.gz | 934,402 | root_id, flow, super_class, class, sub_class, hemilineage, side, nerve |
| connections.csv.gz | base/connections.csv.gz | 50,289,304 | pre_root_id, post_root_id, neuropil, syn_count, nt_type. Pairs with 5 or more synapses, one row per pair per neuropil |
| connections_no_threshold.csv.gz | base/connections_no_threshold.csv.gz | 212,093,967 | same schema, no threshold, Buhmann synapses |
| connections_princeton_no_threshold.csv.gz | base/connections_princeton_no_threshold.csv.gz | 275,679,780 | same schema, no threshold, Princeton synapse table |
| consolidated_cell_types.csv.gz | base/consolidated_cell_types.csv.gz | 901,707 | cell types |
| labels.csv.gz, names.csv.gz | base/ | 4,771,292 and 1,181,576 | community labels, names |
| synapse_coordinates.csv.gz | base/synapse_coordinates.csv.gz | 316,819,225 | per-synapse xyz |
| fafb_v783_princeton_synapse_table.csv.gz | base/fafb_v783_princeton_synapse_table.csv.gz | 2,695,106,039 | full synapse table |
| proofread_connections_783.feather | https://zenodo.org/api/records/10676866/files/proofread_connections_783.feather/content | 852,022,274 | pre_pt_root_id, post_pt_root_id, neuropil, syn_count, gaba_avg, ach_avg, glut_avg, oct_avg, ser_avg, da_avg. No threshold |
| flywire_synapses_783.feather | https://zenodo.org/api/records/10676866/files/flywire_synapses_783.feather/content | 9,492,998,242 | all synapses |
| proofread_root_ids_783.npy | https://zenodo.org/api/records/10676866/files/proofread_root_ids_783.npy/content | 1,114,168 | proofread root IDs |
| Supplemental_file1_neuron_annotations.tsv | https://raw.githubusercontent.com/flyconnectome/flywire_annotations/17fc57722002e1a7d38cdd0c89ac382bf92718da/supplemental_files/Supplemental_file1_neuron_annotations.tsv | 31,718,505 | root_id, flow, super_class, cell_class, cell_type, hemibrain_type, hemilineage, top_nt, side, nerve, more. Pinned at the 2026-05-04 commit the graph invariants use; `main` from 2026-09-29 signs 1,374 neurons, not 1,381, and 9 differently |
| Connectivity_783.parquet | https://github.com/philshiu/Drosophila_brain_model (git clone, 100,804,642 bytes, commit 91bdd1e) | 100,804,642 | Presynaptic_ID, Postsynaptic_ID, Presynaptic_Index, Postsynaptic_Index, Connectivity, Excitatory, Excitatory x Connectivity. Shiu 2024 v783 edge list, 15,091,983 edges down to 1 synapse, 54.5M synapses. `fit.py` reads it from data/flywire-v783/ for the anatomical gain |

Minimal download, about 55 MB. Add connections_no_threshold.csv.gz (212 MB) for the unthresholded list.
```sh
B=https://storage.googleapis.com/flywire-data/codex/data/fafb/783
mkdir -p data/flywire-v783 && cd data/flywire-v783
curl -LO $B/neurons.csv.gz -LO $B/classification.csv.gz -LO $B/connections.csv.gz
curl -LO https://raw.githubusercontent.com/flyconnectome/flywire_annotations/17fc57722002e1a7d38cdd0c89ac382bf92718da/supplemental_files/Supplemental_file1_neuron_annotations.tsv
git clone --depth 1 https://github.com/philshiu/Drosophila_brain_model && cp Drosophila_brain_model/Connectivity_783.parquet . && rm -rf Drosophila_brain_model
```
```python
import pandas as pd
e = pd.read_csv("connections.csv.gz")                 # one row per pair per neuropil
edges = e.groupby(["pre_root_id", "post_root_id"], as_index=False).syn_count.sum()
nodes = pd.read_csv("neurons.csv.gz").merge(pd.read_csv("classification.csv.gz"), on="root_id", how="left")
```

## 2b. Shiu 2024 supplementary tables and split-GAL4 screen

Activation and silencing assay sources. Protocol and mapping are in [held-out assays](../validation/heldout.md). Lives in
`data/shiu-2024/`.

| File | URL | Bytes | Contents |
|---|---|---|---|
| supp_tables.xlsx | https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-07763-9/MediaObjects/41586_2024_7763_MOESM2_ESM.xlsx | 2,539,037 | Supplementary Tables 1-12, one sheet each. 1B sugar MN9 activation, 1C sugar silencing, 2 sugar-circuit predictions, 3 split-GAL4 screen with PER fraction, 7-8 grooming, 9A aversion PER counts, 10 the 164-prediction tally |
| sez_neurons.pickle | https://github.com/philshiu/Drosophila_brain_model (git clone) | 5,114 | dict of 106 split-GAL4 type names to FlyWire v630 root ID lists |
| 2023_03_23_connectivity_630_final.parquet | same clone, commit 91bdd1e | 86,630,944 | his v630 edge list, the columns of Connectivity_783.parquet; `matched.flywire("630")` |
| 2023_03_23_completeness_630_final.csv | same clone | 3,057,611 | v630 root IDs in index order |
| Completeness_783.csv | same clone | 3,327,347 | v783 root IDs in index order |
| model.py, figures.ipynb | same clone | 11,900; 33,229 | his simulator and the populations `matched.protocol` reads from the notebook |

```sh
mkdir -p data/shiu-2024 && cd data/shiu-2024
curl -L -A "Mozilla/5.0" -o supp_tables.xlsx "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-07763-9/MediaObjects/41586_2024_7763_MOESM2_ESM.xlsx"
git clone --depth 1 https://github.com/philshiu/Drosophila_brain_model && cp Drosophila_brain_model/sez_neurons.pickle . && rm -rf Drosophila_brain_model
git clone https://github.com/philshiu/Drosophila_brain_model && git -C Drosophila_brain_model checkout 91bdd1e
cp Drosophila_brain_model/{2023_03_23_*,Completeness_783.csv,model.py,figures.ipynb} . && rm -rf Drosophila_brain_model
```
Reading the xlsx needs `openpyxl` (installed).

## 3. Hemibrain v1.2.1 (Janelia FlyEM, female central brain hemisphere)

| Field | Value |
|---|---|
| Project | https://www.janelia.org/project-team/flyem/hemibrain , Scheffer et al. eLife 2020 |
| neuPrint | `neuprint.janelia.org`, dataset `hemibrain:v1.2.1`, also v1.1. Token required |
| Bulk | `gs://hemibrain/v1.2/` only. The bucket has no v1.2.1 prefix. v1.2.1 is a neuPrint-only patch of v1.2 |
| License | CC-BY 4.0 |
| Auth | GCS: none. neuPrint: token |

| File | URL | Bytes | Contents |
|---|---|---|---|
| exported-traced-adjacencies-v1.2.tar.gz | https://storage.googleapis.com/hemibrain/v1.2/exported-traced-adjacencies-v1.2.tar.gz | 45,872,577 | traced-neurons.csv (bodyId, type, instance), traced-total-connections.csv (bodyId_pre, bodyId_post, weight), traced-roi-connections.csv (per primary ROI), README |
| hemibrain-v1.2-all-traced-adjacencies.tar.gz | https://storage.googleapis.com/hemibrain/v1.2/hemibrain-v1.2-all-traced-adjacencies.tar.gz | 80,815,554 | same tables including cropped traced bodies. **Contents unverified** |
| traced-uncropped-contact-sizes.csv.gz | https://storage.googleapis.com/hemibrain/v1.2/traced-uncropped-contact-sizes.csv.gz | 161,259,596 | contact areas |
| hemibrain-v1.2-skeletons.tar.gz | https://storage.googleapis.com/hemibrain/v1.2/hemibrain-v1.2-skeletons.tar.gz | 1,881,216,175 | SWC skeletons |

```sh
mkdir -p data/hemibrain-v1.2 && cd data/hemibrain-v1.2
curl -LO https://storage.googleapis.com/hemibrain/v1.2/exported-traced-adjacencies-v1.2.tar.gz && tar xzf exported-traced-adjacencies-v1.2.tar.gz
```
Exact v1.2.1 needs neuPrint: `fetch_traced_adjacencies("hemibrain_v121", client=Client("neuprint.janelia.org", "hemibrain:v1.2.1", token=TOKEN))`. About 300 MB, a few minutes.

## 4. What doomfly downloads

Repo https://github.com/nftechie/doomfly. `doom/datasets.json` lists the URLs and `data-provenance/malecns_v1/source.lock.json` pins SHA256 and byte counts.
The setup script fetches three files from the Janelia flat-connectome bucket into `connectome_data/malecns-v1.0/`. `python -m doom.connectome malecns_v1` then normalises them offline. `doom/connectome.py` contains no HTTP code.

| Local name | Source file, base = flat-connectome URL above | Bytes | SHA256 |
|---|---|---|---|
| annotations.feather | body-annotations-male-cns-v1.0-minconf-0.5.feather | 14,483,314 | 2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2 |
| neurotransmitters.feather | body-neurotransmitters-male-cns-v1.0.feather | 43,282,834 | 95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621 |
| edges.feather | connectome-weights-male-cns-v1.0-minconf-0.5.feather | 1,051,241,946 | e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1 |

Node policy: keep rows with non-null `superclass`, drop `status == "Glia"`, no Traced-only filter. Result 166,700 nodes.
Edge policy: keep every edge with both endpoints retained, no weight threshold, autapses kept. Result 25,582,938 edges.
Outputs: catalog.feather, neurons.feather, edges.arrow (pre_index, post_index, synapse_count), report.json.

## Caveats

- The hemibrain all-traced-adjacencies tar was sized but not opened. The neo4j and neuprint-inputs prefixes were listed but not inspected.
- The Codex download page needs Google sign-in. The bucket behind it does not. Bucket paths can move. Zenodo 10676866 is the archival FlyWire edge list.
- neuPrint `male-cns:v1.0` was confirmed through the public datasets endpoint. No queries were run because no token was available.
- Disk: the full MaleCNS flat-connectome set is about 25 GB. The three minimal sets total about 1.3 GB.

## Recording assets: receptor traces, the odour set, the operating point

Fetched 2026-09-13. Every PMC article page and its figure JPGs curl anonymously
(`cdn.ncbi.nlm.nih.gov/pmc/blobs/...jpg`, the URLs in the page HTML); Europe PMC serves the
full-text XML of the open-access ones at
`https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML` and 404s for author
manuscripts, whose PMC page text is the fallback. eLife serves `https://elifesciences.org/articles/<id>.xml`.

| What | Where | Local |
|---|---|---|
| Wilson and Laurent 2005 J Neurosci, PMC6725748: Fig 2 (GABA-A and GABA-B components), 605 x 899 JPG | PMC figure blob `zns0400508600002.jpg` | `data/papers/wilson-laurent-2005/`, digitized by `build_receptors.py` |
| Inada 2017 Fig 4B and 5B | pages 5 and 6 of the author-hosted PDF rendered at 200 dpi (`pymupdf`) | `data/papers/inada-2017/page5.png`, `page6.png` |
| Chen 2026 Curr Biol, PMC13075853, Fig 3 (KC rest, threshold, R_in, tau per class) and Fig S2 (APL) | White Rose eprint 239294, `1-s2.0-S0960982226002058-main.pdf` (3.5 MB, curls) | `data/papers/chen-2026/` |
| Hallem and Carlson 2006 Table S1 (24 Ors x 110 odours, spikes/s above spontaneous, plus the spontaneous rate) | DoOR.data on GitHub, `ropensci/DoOR.data/master/data/Or<x>.csv`, column `Hallem.2006.EN`, row `sfr`; cell.com's supplement is Cloudflare-blocked | `data/hallem-2006/Or*.csv` |
| Hallem and Carlson 2006 Table S2 (24 Ors x 10 odorants at 10^-2, -4, -6 and -8) and Table S1 in full | Cell's supplement, `ars.els-cdn.com/content/image/1-s2.0-S0092867406003631-mmc1.pdf`, tabulated from the PDF's own text | `data/papers/hallem-carlson-2006/mmc1.pdf`, read by `build_hallem.py` into `data/hallem-2006/dose.parquet` |
| Si 2019 Neuron 101:950, the shared ORN activation function and its Hill coefficient, the external check on the dose model's form | PMC6756926 article page with a browser agent; Europe PMC's REST search and `fullTextXML` both answered 500 or 404 | `data/papers/si-2019/page.html`, `main.txt` |
| Receptor to glomerulus | Munch and Galizia 2016 Sci Rep, PMC4766438, Table 1 in the Europe PMC XML | `data/hallem-2006/munch-2016.xml`, read by `build_odour.py` |
| Gouwens and Wilson 2009 (PN rest, E_K), Kazama and Wilson 2008 (unitary EPSP), Olsen and Wilson 2008 and Root 2008 (presynaptic GABA-B), Nagel 2015 (the division), Bhandawat 2007 (the transform, Fig 6a `nihms175728f6.jpg`), Okubo 2020, Apostolopoulou and Lin 2020, Hafez 2023, Currier 2020, Turner-Evans 2017 | PMC pages and figures, eLife XML | `data/papers/<paper>/main.txt` and JPGs |
| Gouwens and Wilson 2009's NEURON model: the three DM1 morphologies as hoc, the fitted constants per figure script | `git clone --depth 1 https://github.com/ModelDBRepository/118662 data/papers/gouwens-wilson-2009/modeldb` (ModelDB 118662, 3.7 MB) | `pn.py` parses `dm1_morph_2.hoc` at `figure_4a_cell3.hoc`'s constants |
| Kazama and Wilson 2008 supplement: the event-detection rule, Fig S2's somatic input resistance per glomerulus, Fig S3's mEPSCs | `kazamalab.riken.jp/pdf/Neuron_Kazama%26Wilson_2008_supplement.pdf` with a browser agent (`data/papers/kazama-wilson-2008/extract_supp.py`); `fitz` extracts the text and renders page 7 | `data/papers/kazama-wilson-2008/supplement.pdf`, `supp.txt`, `supp_S2.png`; read with Fig 2, 4 and Gouwens Fig 7A by `build_kazama.py` into `data/kazama-2008/` |

```sh
mkdir -p data/hallem-2006 && cd data/hallem-2006
for f in $(curl -s https://api.github.com/repos/ropensci/DoOR.data/git/trees/master?recursive=1 | python -c "import json,sys; print(' '.join(x['path'].split('/')[-1] for x in json.load(sys.stdin)['tree'] if x['path'].startswith('data/Or')))") door_response_matrix.csv door_mappings.csv; do curl -sLO https://raw.githubusercontent.com/ropensci/DoOR.data/master/data/$f; done  # kenyon.py reads the two door_ files
curl -s https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4766438/fullTextXML -o munch-2016.xml
```

## The single-cell atlases for the route prior (`build_routes.py`)

Fetched 2026-09-14 into `data/atlases/`. GEO's HTML sits behind a reCAPTCHA; the FTP mirror
serves the supplementary files anonymously (`TRAPS.md`).

| What | Where | Bytes | Local |
|---|---|---|---|
| Davie 2018, the annotated 57k-cell 10x brain: Matrix Market counts, genes, barcodes, annotation | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE107nnn/GSE107451/suppl/GSE107451_DGRP-551_w1118_WholeBrain_57k_0d_1d_3d_6d_9d_15d_30d_50d_10X_DGEM_MEX.mtx.tsv.tar.gz` | 219,256,938 | `GSE107451_57k_DGEM_MEX.tar.gz` |
| Davie 2018's per-cell metadata, `annotation` (116 labels) and `nUMI` | same directory, `..._57k_Metadata.tsv.gz` | 4,642,833 | as named |
| Özel 2021, log-normalised average expression per cluster and stage | `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142787/suppl/GSE142787_Log_normalized_average_expression.xlsx` | 145,820,714 | as named |
| Özel 2021's cluster annotations, Supplementary Table 1 | `https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-020-2879-3/MediaObjects/41586_2020_2879_MOESM4_ESM.xlsx` | 35,904 | `ozel_MOESM4.xlsx` |
| Not joined: Kurmangaliyev 2020 (GSE167266, one 1.46 GB rds), the Fly Cell Atlas head file (`cloud.flycellatlas.org`, loom and h5ad), Croset 2018 (PMC5927767, Drop-seq midbrain) | | | |
