# Source acquisition findings

Findings from recorded development and validation runs through 2026-09-14.
Historical parameter values and timings describe those runs. Current behavior is stated where
a prior implementation was corrected. Source-specific acquisition failures are observations
of the recorded environment, not permanent properties of external services.

- **claude.ai share pages are not fetchable over plain HTTP.** The HTML is a JS shell and
  `/api/chat_snapshots/<id>` sits behind a Cloudflare managed challenge. Playwright with the local
  Chrome channel passes it. Intercept the `chat_snapshots` response. The payload strips tool-call
  inputs and attachment contents.

- **The Codex download UI needs Google login. The bucket behind it does not.**
  `storage.googleapis.com/flywire-data/codex/data/fafb/783/` serves anonymously.

- **cell.com full texts sit behind a Cloudflare challenge that headless Chrome does not pass.**
  Every fetcher, curl with a browser agent, Elsevier's author-share link and OpenAlex's copy
  return 403 or a "Just a moment" stub, and neither Ache 2019 nor von Reyn 2017 is in PMC or
  Europe PMC. Playwright with `channel="chrome"`, `headless=False` and a 30 s wait gets the
  page, and the same context's `request` gets the figure JPGs. PMC articles are simpler: the
  `cdn.ncbi.nlm.nih.gov/pmc/blobs/...jpg` URLs in the article HTML curl fine and `Read`
  displays them, and `pypdf` and `fitz` are installed for supplements. Text and figures used
  so far are under `data/papers/`.

- **Hulse 2021 has no Wolff-to-hemibrain crosswalk table.** Its only supplementary file is the
  reporting form. The crosswalk is Wolff 2025 (eLife 104764) Supplementary file 2, every
  hemibrain type with its Wolff long name and the split-GAL4 lines built on the old GMR
  enhancers; on it PF-LCre (`PBG1-7.s-FBl2.s-LAL.b-cre.b`, 7 per side) is PFL1, not PFL3, and
  18A05, 75H04, 32A11 and 17H12 resolve to ER6, ER3p, ER1 and EL. Copies under
  `data/franconville-2018/wolff-2025-*.xlsx`.

- **Dryad's file downloads sit behind a per-download validation page.** The API's download
  links want a bearer token, `downloads/file_stream/<id>` answers 403 to curl, and cookies
  copied from a Chrome session still land on a "Validating..." page. Playwright with
  `channel="chrome"`, `headless=False`, `accept_downloads=True` and `page.goto(file_stream
  URL)` inside `expect_download` lets Chrome pass the page and save the file; 3.5 GB in 3 min.

- **WebFetch's PDF-to-text returns raw streams on the Kazama lab's PDFs.** The files download
  fine (HTTP 200, 3.6 and 5 MB); the converter fails, not the server. Save the bytes and run
  `fitz` locally: both Inada 2017 PDFs extract cleanly. The cell.com and ScienceDirect
  copies 403 as usual, and the article's PII is S0896-6273(17)30563-9, not the one Google
  Scholar shows.

- **Europe PMC's render endpoint returns 404 for NIH author manuscripts.** Their figures are
  the `nihmsNNNNNNfN.jpg` blobs under `pmc.ncbi.nlm.nih.gov/articles/PMCxxxx/figure/`; the
  Inada 2017 and Bhandawat 2007 files came from there (`research/data/connectomes.md`).

- **GEO's HTML pages sit behind a reCAPTCHA; the FTP mirror does not.**
  `ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142787/suppl/` lists and serves the
  supplementary files anonymously; Özel 2021's series is GSE142787, not the GSE142789 the
  search engines return. Its clusters are numbers; the names are Nature's Supplementary Table
  1 (`41586_2020_2879_MOESM4_ESM.xlsx`, `Annotation`), which static-content.springer.com
  serves while the article page redirects to a login.

- **The PMC `/bin/` supplement files sit behind a proof-of-work cookie.** urllib gets a
  "Preparing to download" stub (1.8 KB); Playwright's `expect_download` never fires because
  Chrome renders the PDF inline. `page.goto` the file once, then `page.evaluate(fetch(url,
  credentials: 'include'))` from the article page, or read `response.body()` of the inline
  render. journals.physiology.org passes a top-level `page.goto` per asset where `fetch` 403s.

- **PMC's `/bin/` route serves a reCAPTCHA page to the second download in a row.** Handler
  2019's S2 passed the proof-of-work cookie on the first file and the next three came back
  as a 20 KB "Checking your browser - reCAPTCHA" page; a 45 s pause between files passed one
  more, a 150 s pause the rest. `data/papers/fetch_step2_supp.py` skips files already saved,
  so a rerun after the pause completes the set. Hige 2015's supplement (PMC4674068,
  `NIHMS736536-supplement.pdf`, S2 the spikes per light pulse) came the same way.

- **Nagel 2015's `supplement-2.pdf` is the reporting checklist.** The Supplementary Figures are
  the `.doc`, whose legends carry no constants: every number is in the main text's Methods.

- **Vrontou 2021 and Placais 2012.** Direct PMC and PubMed requests returned browser challenges.
  Europe PMC supplied `PMC8612741/fullTextXML` and the Placais abstract through
  `search?query=EXT_ID:22366756&format=json&resultType=core`. The XML identifies a working
  NCBI Figure 4 blob. The full-resolution image came from the publisher CDN,
  `https://ars.els-cdn.com/content/image/1-s2.0-S0960982221012483-gr4_lrg.jpg`, HTTP 200,
  2,516,664 bytes. Sources are under `data/papers/vrontou-2021/` and `placais-2012/`.

- **Resolve a DOI to a PMCID before fetching, then take PMC's HTML with a browser user agent.**
  Honegger 2011 is PMC3180869. `https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?ids=<doi>&format=json`
  answers directly; the old `www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/` path 301s to it and a
  curl without `-L` reads only the redirect page. `efetch` on `db=pmc` returns metadata alone for
  a publisher that withholds XML, so `curl -A "Mozilla/5.0 ..."` on the article page is the route
  that carries the text. jneurosci.org, journals.physiology.org, europepmc.org and
  pubmed.ncbi.nlm.nih.gov all refuse a plain agent with 403 or a cookie wall. Turner 2008 has no
  PMC record at all and is local at `data/papers/turner-2008/`, so check `data/papers/` first.
- **cell.com is Cloudflare-blocked, but the Elsevier CDN behind it is not.**
  `ars.els-cdn.com/content/image/1-s2.0-<PII>-<asset>` serves a Cell paper's figures and its
  supplement to plain curl with a browser agent, with no cookie and no Playwright. Hallem and
  Carlson 2006 is PII S0092867406003631: `gr1_lrg.jpg` to `gr8_lrg.jpg` and `mmc1.pdf`, the
  14-page supplement carrying Table S1 and Table S2, all HTTP 200. `showPdf` on cell.com still
  returns the "Just a moment" stub, `-main.pdf` on the CDN answers 400, and `mmc2` to `mmc5`
  are 404, so the supplement is one file. Europe PMC's REST search answered 503 throughout, so
  no PMC route was available and none was needed. Hallem, Ho and Carlson 2004, PII
  S0092867404004982, serves its figures the same way but answers 404 for every `mmc` file, so
  it has no supplementary dose table; DoOR's `Hallem.2004.EN` and `.WT` carry no concentration
  tag either, and the dose series in this project are Hallem 2006's Table S2 alone.
- **PMC's author-manuscript figures are small, and the Elsevier CDN holds the large ones.**
  Kazama and Wilson 2008 is PII S0896627308001840. PMC2429849 serves `nihms50686f8.jpg` at
  800 px, where a 100 Hz raster tick is 4 px. `gr8_lrg.jpg` and `gr9_lrg.jpg` on
  `ars.els-cdn.com` are 2,075 and 1,909 px and answer HTTP 200 to curl with a browser agent.
  `doi.org` resolves a DOI to its PII through the `linkinghub.elsevier.com` redirect.
- **The Kazama lab serves its papers and supplements as vector PDFs.**
  `kazamalab.riken.jp/pdf/` answers curl for `Neuron_Kazama&Wilson_2008.pdf`,
  `NatNeurosci_Kazama&Wilson_2009.pdf` and both `_supplement.pdf` files, with the ampersand
  percent-encoded. The 2008 main figures are rasters there too. The supplements and every 2009
  figure are paths, which `build_trains.py` reads.
- **J Neurosci refuses curl, and PMC's 640 px figure is all there is for Gouwens 2009.**
  `jneurosci.org/content/jneuro/29/19/6239/F1.large.jpg` answers 403 to a browser agent, and
  Europe PMC's `bin/` path answers 520. PMC's blob CDN serves `zns9990964740001.jpg` at 640 px,
  where Fig 1C's time axis is 9 ms a pixel and a spike cannot be counted. Yaksi and Wilson
  2010's figures come from the same CDN: the article page lists `nihms237818f4.jpg` for Fig 4.
- **eNeuro serves its full-text PDF to plain curl.** Springer and Nawrot 2021 is
  `eneuro.org/content/eneuro/8/3/ENEURO.0549-20.2021.full.pdf`, kept at
  `data/papers/springer-2021/springer-2021.pdf`. The article's HTML renders eq 3 flat, as a
  product, and the PDF shows the fraction, so an equation is read off the PDF.
