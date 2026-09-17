# Digitization and observation findings

Findings from recorded development and validation runs through 2026-09-14.
Historical parameter values and timings describe those runs. Current behavior is stated where
a prior implementation was corrected. Source-specific acquisition failures are observations
of the recorded environment, not permanent properties of external services.

- **A pandas column named `sem` is unreachable as an attribute.** `Series.sem` and
  `DataFrame.sem` are methods, so `row.sem` on a Series is the method and `df.sem.iloc[0]`
  raises. `itertuples` rows are fine. Read such columns with `row["sem"]`, or name them
  something pandas does not own.

- **A figure's scale bar is drawn by hand and its pixel extent includes the line caps.** Fig
  4C of Ache 2019 has one 100 ms bar per panel, 36 to 131 px, and the raw extents disagree with
  the theta panels by up to 11%; minus the 4 px line width they agree within 3%. Calibrate time
  from the stimulus trace drawn under the data, the 10-degree step and the 90-degree plateau,
  and use the bar as the check. `build_waveform.py`.

- **The peak of a mean trace is not the mean of per-fly peaks.** Fig 4B's peak times come
  from per-fly traces at 1 ms smoothing; the digitized mean trace's argmax lands within 10 ms
  on the intact traces and 22 ms off on a flat-topped LC4 bump, and in noise when the bump is
  0.3 mV. Score peak times against the paper's number and shapes against the trace.

- **Franconville's `signif1` is not a threshold on `integNorm`.** Significant pairs go down to
  0.027 and non-significant ones up to 0.21 at 20 pulses, since the call is a Mahalanobis
  distance that also weighs the between-fly correlation. A one-number threshold on a
  predicted response caps balanced accuracy below 1 before any model error.

- **Supplementary file 1 has 76 pairs, `stats_per_pair.csv` 70.** Six design pairs, one to
  two flies each, have no result row. `propagation.design()` is the prediction set;
  scoring joins on the parquet and drops the six.

- **Currier's STRF centre is not one pixel.** The filters are centred by centre of mass at
  index [39, 39] but each ROI's strongest 5-degree patch sits a few degrees off, so the type
  filter is the strongest patch of the ROI-mean filter, as the paper reads it, and a lobe is a
  same-sign run beyond three times the first second's SD, since the tail decays to zero
  through the calcium indicator before 0 ms.

- **A pandas `DataFrame.get` reads a column or None; `"class" in df` reads columns too.** A
  test graph without a `class` column must not crash `by_family` or the gate's family rates.

- **Three different quantities near 0.75 in the antennal-lobe literature.** Nagel's retained
  fraction f 0.78 (release 0.22), Nagel and Wilson's LN retained fraction 0.75, and Kazama and
  Wilson 2008's vesicular release probability 0.79 per site. `release = 1 - f`.

- **The iScience 2026 descending-neuron parameter table cites SciPy and Matplotlib for its
  biophysics.** Its R_m 300 MOhm, V_th -40 mV and C_m 72 pF have no experimental provenance;
  never import them.

- **Anti-aliased grey traces bleed into black masks, and label leaders read as traces.** A
  digitizer that follows a black run walks onto a grey trace's edge pixels, onto a leader line
  and into text; the fixes in `build_receptors.py` are a windowed slope-extrapolated tracker,
  connected-component cleaning, masking the text and label rows, and drawing the samples back
  onto the panel before believing a fit.

- **DoOR's RData holds the responses; the receptor-to-glomerulus map is Munch and Galizia
  2016 Table 1.** The DoOR CSVs carry Or names only; the glomerulus per Or, and so the MaleCNS
  ORN type, comes from the Table 1 XML (`build_odour.py`), not from the response files.

- **pandas 3's `astype(str)` keeps a missing value missing.** A gene column with one NaN
  yields a float in the iteration and `.lower()` fails; `fillna("")` first.

- **DoOR's merged matrix is indexed by InChIKey and scaled per receptor.** The odour names sit
  in the per-receptor CSVs (`Name`, `InChIKey`); the matrix's 0 to 1 values back-transform to a
  study's spikes/s with `door_response_range.csv` (Hallem.2006.EN: -24 to 294). Hallem's own
  screen has neither 3-octanol nor 4-methylcyclohexanol, Turner's and Chen's odours, and
  DoOR covers the second on 19 of 52 receptors.

- **The digitized bar chart's tallest bar is not the first label.** A dash of the box around
  Dweck's bars is tinted like a bar on the PMC blob and its shortest bar is one pixel, so a
  column-order read shifted every class by one; the count check (32 bars) passed by accident.
  Read a bar chart against the paper's stated mean and range before trusting its order.

- **Accumulated EPSP voltage is not an individual EPSC amplitude.** Kazama's VM2 read
  subtracts the current before each stimulus and averages the peak over 0.6 ms. The old DM6
  voltage ratio included temporal summation. `operating.epsc_train` reads the isolated
  synapse's kernel conductances at the -65 mV voltage-clamp command.

- **An anatomical event count needs an inclusion rule.** DM4's 291.4 events/s is the mean
  from its cognate ORNs alone. Counting every ORN with a positive contact gives 1,266 and
  787 into the two adPNs. Weak contacts may fall below a recording's detection threshold.
  Compare amplitude distributions before equating anatomical arrivals with counted events.

- **Population correlations depend on the axis.** ORN rates per glomerulus and prescribed
  PN rates per cell weight glomeruli differently. Name both axes before interpreting their
  correlations as a change introduced by the ORN-to-PN transfer function.

- **Inada's current step and APL light have different durations.** Fig 4C uses a 500 ms
  current step. Fig 5B's amber bar spans twice its 500 ms scale. `APL_LIGHT_MS` is 1,000 ms,
  separate from `STEP_MS`; reusing the latter truncates the APL drug assay.

- **Nagel 2015's "half-width of about 50 ms" is not what Kazama and Wilson's Fig 2A shows.**
  Digitized at the panel's own bars the VM2 uEPSP is 6.2 mV wide 26 ms at half-maximum, a
  half-decay of about 25 ms. A constant quoted from a figure by another paper is read off the
  figure before it pins a membrane (`build_kazama.py`).

- **A paper's smoothing is stated at its sampling rate, not the figure's.** Kazama's five
  binomial passes at 10 kHz blur 0.16 ms; the same five passes at the figure's 1 ms pitch
  flatten a unitary event by a quarter and take a 6 pA event's slope under any threshold.
  Match the passes to the sampling (`kazama.SMOOTH` is one at 1 ms) and read the model at the
  same pitch.

- **`DM4_adPN` 571 is a mixed cell on this graph.** It carries 684 contacts from 20 DL2v
  ORNs, 34 each, beside its 2,156 from DM4's 32; its sibling 622 carries 58 from 16 DM1 ORNs,
  3.6 each. An inclusion rule by type label counts DL2v's rate as off-glomerular drive; read
  the two DM4 PNs apart (`kazama.py` prints both).

- **A selected display trace is a weak population-rate constraint.** Kazama Fig 2C has
  nine detected events in 209 ms, or 43.06 events/s. The earlier 14 to 71 interval used
  an approximate two-standard-error calculation. The exact central 95% Poisson interval is
  19.69 to 81.75 events/s under independent stationary counting. Figure selection, detector
  merging, and non-Poisson timing add uncertainty. Step 3's 72 events/s lies inside that
  exact interval. Source figure and historical raw outputs retain their original values.

- **At a -65 mV hold, GABA-A is inward.** `E_I` -60 sits above the command, so a clamp
  current written as `-g (E - V)` carries `gi` with the same sign as `ge`; a test that checks
  the sign on `ge` alone passes with `gi` backwards.

- **A cable's unitary does not scale from a saturated site.** Solving one site at 1 nS and
  scaling the somatic peak read the width 30% wide and the clamp charge at a fraction of
  itself: a 0.3 um branch at 1 nS sits near the reversal. Solve the conductance to the
  recorded peak under the local driving force (`pn.SECANT`).

- **The clamp's first sample carries the event.** Subtracting it as a baseline shifts every
  sample of a 3,000-step trace and the charge by that times the length. Reads in deviations
  from rest have a zero baseline by construction; subtract nothing.

- **A single depleting resource has a floor between two trains.** After conditioning at one
  interval, the steady state at a shorter interval cannot fall below the intervals' ratio,
  50 over 143 ms for Kazama's 7 then 20 Hz. Their tenth over first, 0.36, sits at that floor;
  a fit on the tenth alone runs to release 1 with a flat train. The curve is the observable.

- **Hollow markers are holes in the ink.** `fill_holes` minus the mask finds a figure's open
  markers; a closing mends an outline a curve crosses; the centroid's offset in its box
  separates triangles from circles where the fill ratio does not; the legend's are excluded by
  position (`build_kazama.hollow_markers`). Filled dots that overlap into one cluster cannot
  be told apart, so the text's number stands for them.

- **The 3.4 mV voltage SD is a specific Gouwens DM1 whole-cell trace.** Matching DM1
  identity alone does not match holding/seal conditions or ORN rates. The model's estimated
  cell-attached operating voltage differs from the zero-hold whole-cell preparation. The
  default graph supplies about 2,019 and 2,105 cognate DM1 arrivals/s, with additional weak
  noncognate inputs. The source figure is not a general PN variance target.

- **A point LIF's firing-state mean voltage is not automatically the recorded soma.**
  Resetting the point voltage limits its mean while a remote spike-initiation site can keep
  firing during somatic hyperpolarization. The gradual Gouwens somatic f-V curve therefore
  constrains the observation frame and cellular dynamics jointly, not threshold softness alone.

- **Gouwens' ModelDB soma is a 1 um stub.** `cable_0` is a 1 um cylinder of 10 um diameter
  (32 um2); the soma's body is the first 8 um of `cable_1`, which tapers from 10 to 0.4 um
  over 64 um. The neurite's membrane sits between the soma and the hub, so a reduction that
  puts it at the soma misses the hub's resistance by 15%; solve the three conductances from
  the four DC reads instead (`pn.reduce`).

- **The full passive cable's distributed-input transfer differs from somatic-current transfer.**
  The distributed-input SIZ/soma EPSP ratio is about 1.00. That ratio does not license
  multiplying an assumed SIZ threshold by soma-to-SIZ attenuation. For tuft input the SIZ is a
  side branch 10 um down the axon, as the soma is a side branch down the neurite. Step 3's
  0.996 and 241 nS divided the tuft's attenuation by the SIZ's own. From the bifurcation the
  tuft reads 0.966 and the coupling is 27.8 nS
  ([PN measurement](../olfaction/pn-measurement.md#the-reduction)).

- **A non-unique MultiIndex makes a scalar lookup a Series.** After `resting.parquet` gained
  the train and f-V rows, `at[("event amplitude", "DM4")]` came back as a Series and `float()`
  failed; select the one-number rows first (`operating.scalar_rows`).

- **Overlapping scatter markers split into fragments along the front marker's outline.** Hige
  S2D's two PPL1-a'2a2 cells at 9.6 and 9.3 spikes are three green fragments. `build_hige.py`
  closes the fill mask, then reads a blob of height h as round(h / diameter) markers with
  centres evenly spaced, and checks the count per driver against the legend's n 9. A
  representative cell's raster (S2A, 13.3 spikes on the first pulse) must land inside the
  summary panel's range (12.4 to 18.5), and the red pulse lines under the trace calibrate
  time, the 200 ms bar being the check less its two line caps.

- **Read a figure's panel before naming what it holds.** Kazama and Wilson 2008 Fig 8C was
  listed as current steps for an f-I curve. It is a five-trial raster of one PN at one unstated
  current. `build_kazama.raster` reads a tick through its band's mid row, since a tick's
  anti-aliased ends fail an all-rows test. A run wider than the median tick is that many
  abutting ticks. An example cell is not the text's n 8 mean: this cell ends at 1.23 of its
  start where the text reads 1.042, so the gate checks the sign and not the mean
  ([PN current step](../olfaction/pn-current-step.md)).

- **A vector PDF gives a panel's numbers at the page's own coordinates.** Kazama and Wilson
  2008's supplement and the 2009 paper draw markers, whiskers, ticks and traces as paths, so
  `fitz`'s `get_drawings` reads a marker's centre and a whisker's ends exactly, and
  `build_trains.calibrated` checks each axis constant against a drawn tick. Survey a PDF's
  drawing count per page before cropping a raster of it. `fitz.Rect.intersects` is false for a
  tick, whose rectangle has no area, so a clip test compares coordinates. A stroked curve can
  arrive as a filled outline, out along one edge and back along the other, so average the
  vertices per column.

- **Touching markers are read through each one's own column.** Fig 9C's 10, 15 and 20 Hz markers
  merge into one blob under any opening. A neighbour a marker's radius away has no chord in
  the column through a marker's centre, so the grey frequency dots under the axis give the
  columns and each column gives its own marker. The panel's unit row carries no spread by
  definition, so its whisker read is the marker's edge and is set to zero.

- **A histogram that sums to one inside its axis is truncated.** Kazama 2009 Fig 5c's bins sum
  to 1.000 inside 500 ms with a mean of 164 ms, a 6.1 Hz ORN where the text reads 3.44. The
  tail past the axis is an assumption that the mean rate fixes once its shape is declared.

- **A scatter's regression line drawn to a fixed point hides a difference between models.**
  Every reading of Fig 8G passes through the first pulse's (1, 1). Over the whole axis the two
  release readings give slopes 1.00 and 0.96, and over the cloud's own span 1.00 and 0.48.
  Read the cloud's span off its ink and compare there.

- **Coloured traces separate by channel bounds, and a hidden trace is interpolated.** Kazama Fig
  9B's 20, 100 and 200 Hz currents are magenta, blue and green, and the 50 Hz one shares the
  dark ink with the scale bar, its labels and the legend, which are cut out by box. Where one
  trace covers another the covered one has no ink, so its columns are interpolated.

- **A trace averaged over cells does not give the panel's mean of per-cell ratios.** Fig 9B's
  charges in 100 ms over the 100 Hz trace's read 0.30 and 0.78 at 20 and 50 Hz where Fig 9C
  reads 0.20 and 0.66 from the same four cells. The 500 ms window agrees. Gate the builder
  on the window that agrees and print the other: a bar widened to pass is fitted to the miss.

- **A column's median ink row ignores a one-pixel spike.** Gouwens Fig 1C is a 2.5 s voltage
  trace at 9 ms a pixel. The mean of a column's ink rows rises with every spike in it. The
  median over columns of each column's median row does not, and the columns' MAD gives the SD.
  The count of tall columns is a floor on the spikes and nothing more. The panel's dark ink
  also holds the 500 ms bar, its label and the `I hold` labels: left in, they read 69 spike
  columns at 0 pA where the trace holds 19, so cut them by row and by column.
