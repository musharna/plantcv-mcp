# Changelog

All notable changes to `plantcv-mcp` are recorded here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Deprecated

- **No longer maintained.** Pre-registered tests found no edge over Claude with its own
  PlantCV code, on accuracy (2026-10) or on photos with an empty pot, several plants or a
  plant cut off by the frame (2026-12; `benchmarks/agent_qa/rescue_2026-12-02/`). The
  README says so at the top; no further releases.

## [1.20.0] — 2026-11-15

### Changed

- **`measure` refuses a mask that is probably the background.** A mask over
  half the frame (`implausible_coverage`) used to come back as 17 traits with a
  warning beside them; it is now refused with `MeasureRefusedError`, as
  `count_leaves` and `measure_morphology` already did. Two cases are still
  measured. A plant-green mask (a plant cropped to its pot) is measured as
  before and the result now also carries `plant_fills_frame`. Any other subject
  that really fills the frame, such as a close-up of one leaf, is measured when
  the call passes the new `allow_implausible_coverage=true`; the traits come
  back with the warning attached, as they did before. A caller that relied on
  the old behavior adds that argument. Masks at or under half the frame,
  `measure_images` and `measure_regions` are unchanged.

### Security

- `uv.lock` pins opentelemetry-api 1.45.2 (was 1.45.1) for GHSA-mf5v-w3w3-f6cg
  and tornado 6.6.1 (was 6.6) for GHSA-5cjw-f85j-cv6r, each fixed in the pinned
  version. The lock is what checkouts and CI install; a `uvx` install resolves
  its own.

## [1.19.3] — 2026-11-13

### Fixed

- **The README said the server refuses numbers from a degenerate segmentation,
  and listed an inverted mask among the refusals. `measure` does not refuse
  it.** On the README's own inverted example (96.1% of the frame) `measure`
  returns all 17 traits with `implausible_coverage` attached, while
  `measure_images` withholds them and `count_leaves` and `measure_morphology`
  refuse. The README, the guide (a new per-tool table under "Warnings and
  refusals"), `CONTRIBUTING.md`, `CITATION.cff`, `.zenodo.json` and
  `measure`'s own description now say which tools refuse and which warn. The
  behavior is unchanged.
- The README and the guide said the server writes only the lens-corrected
  image (plus the SAM checkpoint and temporary copies). `crop_image`, added in
  1.18.0, also writes `<image>_crop_x<x>_y<y>_w<w>_h<h>.png` beside its input
  and replaces it when the same box is cropped again. Both lists now name
  every file the server writes and when it overwrites one, and
  `tests/test_documented_writes.py` fails if a tool the server marks as not
  read-only is missing from either list.
- `count_leaves`'s description no longer says a seeded split prefers the
  narrowest neck. At its compactness each pixel goes to its nearest seed, so
  the cut falls midway between neighboring seeds wherever the neck is
  (measured on the tests' dumbbell, its neck at x 179-221: seeds at x 75 and
  215 cut at x 146, through a disc). It now says to put each seed at the
  center of its object. The split itself is unchanged.
- `segment_hyperspectral` with `object_type="dark"` now says a threshold at
  the index's exact maximum selects every pixel, and no longer says a
  threshold at the exact minimum selects nothing. PlantCV's dark threshold
  (OpenCV `THRESH_BINARY_INV`) keeps values at or below the threshold; the
  warning had assumed strictly below.
- **The nightly mutation run recorded mutants as timeouts that never got a
  result.** mutmut forks each mutant from the process that ran its stats
  pass, and that pass had started libgomp's OpenMP thread pool through
  scikit-learn's KMeans (`pcv.roi.auto_grid`). The forked child has none of
  those threads, so its first KMeans waited forever: on 2026-11-06 all 52
  timeouts had a test that reaches KMeans, and none of the 1,158 survivors
  did. `tests/conftest.py` now sets `OMP_NUM_THREADS=1` whenever mutmut is
  running the suite. Control: without it, a child forked after KMeans hangs.

## [1.19.2] — 2026-11-01

### Changed

- `segment` with `rules` now raises `threshold_inside_mode` too, once for each
  `otsu` or `triangle` rule whose cut falls inside a histogram mode. Under
  `combine: "and"` it warns only when every rule is such a rule and every one
  fires, since one clean rule keeps the background out of an intersection.
  Before, any `rules` call skipped the warning. On 739 held-out pot crops with
  `a` OR `b` Otsu rules it fires on 355 of 359 overcounts and 2 of 362 right
  answers; with `and`, on 227 of 247 and none of 320.

## [1.19.1] — 2026-11-01

### Changed

- `suggest_segmentation` now carries `threshold_inside_mode` in
  `polarity.warnings`, so the warning arrives before `segment` is run. Before,
  it recommended the failing cut on a young rosette as unambiguous and said
  nothing.

## [1.19.0] — 2026-11-01

### Added

- Warning `threshold_inside_mode` from `segment` and `measure_images` when an
  `otsu` or `triangle` threshold cuts through the bulk of the channel's
  histogram instead of a valley. That is what happens when the plant is a small
  part of the frame: the threshold splits the background, and part of it joins
  the mask unseen by the other guards. Tested on 739 held-out pot crops from the
  field benchmark: it fires on all 351 where Otsu overcounts (median 8 times the
  true area) and on 6 of 354 where Otsu is right. It advises and does not block
  a batch.

## [1.18.3] — 2026-11-01

### Fixed

- `method="triangle"` is now the triangle threshold. It called PlantCV's
  `threshold.triangle`, which in PlantCV 4.11.3 computes the triangle value and
  then thresholds with Otsu, so every `triangle` mask was Otsu's. It now uses
  OpenCV's triangle threshold. On a small plant the two can differ a lot: on 40
  annotated pot crops from the 2026-10-31 field benchmark, Otsu overcounts every
  plant under about 5% of the crop and triangle gets 9 of those 14 right, though
  not on every crop of the same plant.
- `suggest_segmentation`'s threshold sheet shows Otsu and triangle side by side,
  each labelled with its threshold. It was the Otsu panel alone.

## [1.18.2] — 2026-11-01

### Fixed

- `measure_regions` and `measure_images` check that `coord` and `spacing` are two
  integers and refuse anything else with `RegionSpecError`. A direct Python call
  with infinity raised `OverflowError` (fuzz #174), and 10.7 or `True` was
  silently taken as 10 or 1. Over MCP the argument model already refused
  non-finite and fractional numbers, so no client could reach the crash; a test
  now holds that.

### Documentation

- docs/EVAL.md adds SAM 2.1 (Hiera-L) to the grown-rosette undercount screen: it
  counts fewer leaves than ViT-B (91 of 116 against 109) and offers a usable mask for
  none of the 17 hard centre leaves, so it is not a fix and the tool stays on ViT-B.

## [1.18.1] — 2026-10-31

### Fixed

- `refine.validate_ops` refuses an `ops` that is not a list (a number, a bool, a
  string, or one op object not wrapped in a list) with `RefineSpecError`. A truthy
  scalar escaped as a raw `TypeError` (#155, found by fuzzing). Library callers
  only: the `refine` tool's argument schema already refused these.

### Documentation

- docs/EVAL.md traces `segment_leaves_sam`'s remaining undercount on grown rosettes:
  most missed leaves are the small ones packed at the centre, where Segment Anything
  offers only masks of the whole cluster. A second pass zoomed on the uncovered parts
  and the larger ViT-L and ViT-H checkpoints were screened and did not fix it, so the
  tool stays on ViT-B.

### Changed

- `uv.lock` moves mcp to 2.3.0, pydantic to 2.14.1, torch to 2.14.1, torchvision to
  0.29.2 and ruff to 0.17.2 (#136), and CI's actions to their latest minor versions
  (#130). The lock is what checkouts and CI install; a `uvx` install resolves its own.

## [1.18.0] — 2026-10-29

Fixes from the 2026-10-24 field benchmark's leaf-count family (F2), where every
server run counted one pot's leaves by eye and the counters could not be pointed
at a pot, and from the diagnosis of SAM's over-count that followed.

### Added

- `crop_image(image_path, x, y, w, h, output_path)` writes a box of the image as
  its own lossless PNG (next to the input under a derived name, or to a new
  `output_path`) and returns its path. Every segmenter and both leaf counters
  take a whole frame, and a 20-pot tray is one frame; the crop is a frame of one
  pot, so the coverage guards and the polarity report judge the pot. The write
  path (symlink and directory refusals, exclusive create, read roots) is now one
  helper shared with `correct_lens_distortion`.
- `refine()` reports `fill_holes_flooded` when a `fill_holes` op fills more
  pixels than the mask held before it: a ring (a pot rim, specks along the frame
  edge) enclosed background. On a real seedling's pot cell `fill_holes` turned
  16% of the frame into 99.6% and the only warning said the polarity was
  inverted, which it was not.

### Changed

- `suggest_segmentation`'s polarity report recommends the **greener** polarity
  when that side is green (mean excess green at least 0.10) and leads by at least
  0.05, and falls back to "covers less of the frame" otherwise. Coverage alone
  picked the soil for every grown rosette that filled its pot (a SAM count of 2
  for a 29-leaf plant). Each polarity now reports `excess_green`, and `basis`
  starts with the rule that decided (`greenness`, `coverage` or `undecided`);
  `ambiguous` is set only when neither decides. A non-green plant (purple,
  senescent, grey images) still goes by coverage.
- `count_leaves` (both splits) and `segment_leaves_sam` no longer refuse a mask
  over half the frame when it is plant green (mean excess green at least 0.20);
  they count it and say so (`plant_fills_frame`). The refusal rested on the same
  premise as the old polarity rule, so a grown rosette cropped to its pot (56-86%
  of the crop, 0.28-0.32) could never be counted. Background masks over half the
  frame scored 0.123 or less on all 46 benchmark images and are still refused.

### Fixed

- `segment_leaves_sam` no longer counts the soil between a grown rosette's
  leaves. `refine(fill_holes)` adds those enclosed gaps to the mask, SAM outlines
  each as a crisp object (predicted IoU 0.86-0.97), and the "on the plant" test
  checked the filled mask, so they passed: 22 of the masks counted on five grown
  Tray 032 plants lay on no annotated leaf. Sessions now keep the pixels
  `segment()` took as plant through every `refine()`, and a candidate must lie
  at least 80% on those. Every gap mask was at most 37% on them; 109 of 113
  leaf masks were at least 83%. **The held-out figures get worse** (Tray 032
  young −0.60 / 1.10 MAE → −1.35 / 1.45; grown +0.23 / 1.77 → −2.77 / 2.77): the
  gaps had been cancelling an undercount of hidden and merged leaves, by an amount
  that depended on how much soil a rosette enclosed (+3 to +6 on grown plants
  cropped to their pots). docs/EVAL.md has the before/after table.

### Security

- `uv.lock` pins filelock 4.2.4 (was 4.0.1), msgpack 1.2.4 (was 1.2.1),
  setuptools 84.2.1 (was 84.0.0) and tornado 6.6 (was 6.5.9), clearing the 19
  open Dependabot advisories against the lock (2 high: filelock
  GHSA-v4x8-3wr5-3wq8, msgpack GHSA-j586-36cw-2gc2). The lock is what checkouts
  and CI install; a `uvx` install resolves its own.

## [1.17.2] — 2026-10-26

### Fixed

- `measure_regions` no longer times out on field trays. PlantCV's
  `create_labels(roi_type="partial")` filled a full frame once per ROI per
  contour, so a 4x5 grid on a 2560x1920 tray with 6.2k-6.6k mask contours took
  over 900 s per call (all 4 timeouts of the 2026-10-24 field benchmark). The
  labels are now computed per contour tree inside its bounding box
  (`labels.py`), a few seconds on the same masks, and are tested pixel-identical
  to PlantCV's on synthetic masks and real tray masks. A new work-count
  workload (`measure_regions_fragmented`) goes red if the per-contour passes
  come back.
- `measure` (whole-mask traits) used the same PlantCV labeller with one
  full-frame ROI, so its cost was contours x frame: 12 s on a field tray with
  1.3k contours and 17 s with 2.9k. It now uses the same labeller as
  `measure_regions`, about 2.0-2.5 s on those trays, with identical traits
  (size and colour, histograms included). A test refuses any new
  `pcv.create_labels` call site, and the `measure_fragmented` work count goes
  red if the per-contour passes come back.

### Security

- `uv.lock` pins opentelemetry-api 1.45.1 (was 1.44.0) for CVE-2026-114603, fixed in
  1.45.1. The lock is what checkouts and CI install; a `uvx` install resolves its own.

## [1.17.1] — 2026-10-20

### Fixed

- Install on Python 3.14: PlantCV 4.11.3 needs SciPy below 1.16, which has no
  3.14 wheels, so `uvx plantcv-mcp` on a 3.14 default failed building SciPy.
  The README's launch commands and the registry entry now pass `--python 3.13`,
  and `.python-version` sets 3.13 for checkouts.

### Security

- `uv.lock` pins Pillow 13.0.0 (was 12.3.0) for CVE-2026-112395, -112397, -112400,
  -112404, -112895, -112896, -112897 and -112899, all fixed in 13.0.0. The lock is what
  checkouts and CI install; a `uvx` install resolves its own, already 13.0.0.

## [1.17.0] — 2026-10-19

### Added

- `segment(rules=[...], combine="or"|"and")`: threshold several channels
  at once, each rule an automatic threshold (`channel`, `method`,
  `object_type`) or an explicit inclusive value range (`channel`, `min`,
  `max`; `h` is OpenCV hue, 0-179), the masks joined pixel by pixel. For a
  plant no one channel captures: a* finds the green leaves and b* the
  yellowed ones. Malformed rules, and rules passed beside `channel`, are
  refused by name before any pixel is read.
- `count_leaves(seeds=[[x, y], ...])`: a seeded split for touching objects
  the automatic watershed merges. One region per seed, by a compact
  watershed on PlantCV's own landscape (the negated distance transform);
  the count is the number of seeds and says so (`seeded_count`).
- `zoom_image(image_path, x, y, w, h, scale)`: the box enlarged, so a model
  with no Bash can look closely (in the 2026-10-17 benchmark, Claude with
  Bash enlarged the plant before counting leaves in 21 of 24 runs).
- `traits=[...]` on `measure` and `measure_regions`: only the named traits.
  A 20-pot `measure_regions` returned ~12,000 tokens of trait tables per
  call in that benchmark; an unknown name is refused with the available ones.
- `benchmarks/agent_qa/run.py --server-spec git+https://...@<sha>` and
  `--exclude-newer`: run the benchmark against an unreleased commit, recorded
  in every row and in `versions.json`; `diagnose.py` breaks each arm's tokens
  down by fixed context, tool output, turns and cache use.
- `benchmarks/agent_qa/rerun_2026-10-18/`: a pre-registered re-run of the
  Bash and server setups against commit 051aff0. Tie under the pre-registered
  rule: 42 against 44 questions right in every run, p = 0.63 (10-17: 37 against
  41, server answers right 119 → 132 of 138).
- `benchmarks/agent_qa/`: an agent benchmark. 46 questions about rendered
  plant scenes (textured soil, algae, moss, straw, pots, overlapping and
  yellowed leaves, a tilted size marker) with exactly known answers (area, height/width, area in mm²
  from a size marker, trays, leaf counts, hue and yellow share), asked to
  Claude with no tools, with Bash + PlantCV/OpenCV + web, and with this
  server (plus Read). One validity rule for every setup, a leak scan of
  every transcript, two no-model controls (median answer, one colour cut),
  bootstrap intervals and a paired test. Result of the 414-run sweep: the
  server was not more accurate than Claude's own OpenCV code (86.2% vs
  95.7% of answers right, paired p = 0.18) and cost more ($0.071 vs $0.039
  median per answer); a colour cut alone answers 28 of the 46 questions.
- `benchmarks/perf/workcount.py`: a work-count ratchet. Each main tool runs
  one fixed workload through the tool layer, and the calls into this
  package, OpenCV and PlantCV, and the processes started, must equal
  `benchmarks/perf/baseline.json` exactly. It runs as a CI step on every
  Python in the matrix. It found that `measure_regions` in `auto_grid` mode
  starts two processes on its first call in a process (`lscpu` from loky
  and `ldconfig -p` from threadpoolctl, through PlantCV's scikit-learn
  KMeans).

### Fixed

- The server instructions now say, before naming any tool, that a client lists
  each tool under its own prefix (`mcp__plantcv__zoom_image` in Claude Code).
  In the 2026-10-18 benchmark, 23 runs copied the bare name `zoom_image` from
  the instructions, and each call was refused as an unknown tool.

### Changed

- README shorter, with the benchmark chart; the tools table and guard rationale moved to the guide.

## [1.16.1] — 2026-09-26

### Changed

- README and guide corrected: batch mode (`measure_images`) returns numbers
  without an overlay, and the server also writes the Segment Anything
  checkpoint cache and short-lived temporary copies of ENVI and FLIR inputs.
- `docs/superpowers/` (internal design and planning notes) removed from the
  tree; the files remain in git history. Paths to it in older entries below
  now point there.
- SECURITY.md: reports go through GitHub private vulnerability reporting only; the personal email is removed.

## [1.16.0] — 2026-09-23

Fixes from the MCP bug audit of 2026-09-22. Each one is reproduced through a
real in-process MCP client in `tests/test_tool_boundary.py`, and each test was
seen to fail on the old code.

### Fixed

- **`measure_images` structured output kept only part of the result.** Its
  output schema was a narrower copy of what `batch.py` returns, and pydantic
  drops keys a TypedDict does not declare. A grid batch came back on the
  structured channel with `traits: null`, no `regions`, and no
  `not_run_paths`/`duplicates_dropped`. The contract now lives in `batch.py`.
  Every output TypedDict forbids undeclared keys, so any future drift fails the
  call instead of dropping data, and every structured tool publishes
  `additionalProperties: false`.
- **A bad batch recipe is one error.** `px_per_mm` ≤ 0 and an adaptive
  `ksize` < 3 used to return `isError: false` with every image refused for the
  same reason. They are now checked before any image is read.
- **A failed call no longer evicts a live session.** `segment`, `refine`,
  `segment_hyperspectral` and `segment_thermal` stored the session before
  rendering its overlay, so a render failure inserted an unseen session and
  evicted the oldest one from the 8-session store.
- **Non-finite pixels no longer break ranges.** One ±Inf pixel made thermal
  `frame_range` (and a hyperspectral `index_range`) print `Infinity`. It also
  failed `measure_thermal`'s output schema and rendered the thermal overlay
  black. Ranges now cover the finite values only.
- **16-bit colour images are refused at decode**, with the conversion to make.
  They used to pass the channel check and crash inside OpenCV.
- **Thin images get a preview.** A 2×3000 image made `segment` fail on a
  zero-size resize. A 1 px image did the same to `suggest_segmentation`.
- **`indices=[]` is refused** by `measure_spectral` and `measure_regions`.
  It used to measure NDVI silently.

### Changed

- **Size, count and iteration arguments have ceilings as well as floors**, all
  stated in the new `limits.py` (#117):
  - `refine` kernel ops may not reach, as (ksize − 1) × iterations + 1, past
    the mask's longest edge. A 3×3 dilation 200000 times asked OpenCV for
    160 GB, and `ksize=2e9` leaked a MemoryError.
  - Checkerboard corners are limited to 2–200 per side (10⁶ × 10⁶ sized a
    10.9 TiB grid).
  - The adaptive-threshold `ksize` is limited to 3–1001 and `offset` to ±255.
  - `fill_size` < 0 is refused by all four segmenters. PlantCV used to treat
    it silently as 0.
- **`calibrate_scale_from_marker` never returns a scale `measure` would
  refuse.** `marker_length_mm` must be finite. The resulting `px_per_mm`
  passes the same `check_px_per_mm` rule as `measure`: 1e-320 mm used to give
  `inf`, and NaN/inf used to pass the `> 0` check (#117).
- `pydantic` is declared as a direct dependency (it was already installed
  through `mcp`).

## [1.15.0] — 2026-09-19

An optional learned leaf-instance count. 1.14.0 measured `count_leaves()` and found it
three to eight leaves wrong on real rosettes, and its guide ended "a learned instance
segmenter would do better; none is bundled". This release adds one as an optional extra
and measures it on the same plants.

### Added

- **`segment_leaves_sam(session_id, checkpoint_path=None, download_checkpoint=False,
  device="cpu", px_per_mm=None)`.** Segment Anything ViT-B (Apache-2.0), prompted on a
  32×32 point grid restricted to the session mask, with a fixed post-filter (SAM's own
  scores, at least 80% on the mask, 0.2%–40% of the plant, smallest first, dropped once
  half covered). Same `instances` table, numbered overlay, session, stale-image,
  isolation-worker, lineage and engine handling as `count_leaves()`, plus
  `mask_coverage`, `candidate_masks`, `device` and a `model` block. New advisory
  `low_instance_coverage` (instances cover under 50% of the mask); `multi_object_mask`
  and the carried mask-level warnings apply as they do to `count_leaves()`.
- **The `sam` extra.** `pip install "plantcv-mcp[sam]"` adds torch, torchvision and
  `segment-anything==1.0`. The base install has no new dependency, imports and runs
  without them, lists the tool, and refuses a call with `SamNotInstalledError` and the
  install command. It never substitutes the watershed.
- **Its error is measured.** Held-out Aberystwyth Tray 032, through `segment` →
  `refine(fill_holes, keep_largest)` → the tool, against the watershed at its default
  on the same sessions: 20 young rosettes, mean error −0.60, MAE 1.10, 6 exact
  (watershed −3.20 / 3.20 / 0); 13 grown rosettes, +0.23 / 1.77 / 2 (watershed −5.38 /
  7.85 / 0). About 20 s per plant on a 6-thread CPU and 3.8 GB peak memory, against
  under 0.1 s. Every constant was chosen on Tray 031. `docs/EVAL.md` has the method,
  the development-tray table and the mutants; `scripts/eval_leaf_count_sam.py`
  reproduces the figures.
- **The checkpoint is never loaded unverified.** Its SHA-256 is pinned in the source
  and checked on the open file handle that is then loaded, with
  `torch.load(weights_only=True)`. A mismatch is `CheckpointVerificationError`. Upstream
  publishes no SHA-256; the pin is the hash of the file fetched from the official URL
  on 2026-09-19 (its MD5 matches the prefix in the upstream file name).
- **A download only when asked for.** `download_checkpoint=true` fetches the one fixed
  https URL into the cache directory; a response longer than the expected size is
  abandoned, a wrong hash is discarded and not cached, and a network failure is
  `CheckpointDownloadError`. With read roots configured, the checkpoint and the cache
  must be inside them, checked before any request. This is the server's only network
  access, and the tool is annotated `open_world_hint=true`, `read_only_hint=false`.
- **CPU unless told otherwise.** `device` defaults to `"cpu"`; `"cuda"` or `"cuda:N"`
  must be passed explicitly, and an unavailable device is `SamDeviceError`, not a
  fallback.

### Changed

- `describe_instances()` in `leaves.py` now builds the instance table and numbered
  overlay for both tools; `count_leaves()` output is unchanged (its tests did not move).
- CI: a separate `sam` job installs the extra (CPU wheels from PyTorch's index, pinned
  in `uv.lock`), caches the checkpoint, and runs only the SAM tests. Every
  `--all-extras` in `guardrails.yml` and `nightly-guardrails.yml` carries
  `--no-extra sam`, and a test fails those jobs if torch appears in them.
- `SECURITY.md` and the guide's trust-boundary section state the one outbound request.

## [1.14.0] — 2026-09-18

A leaf-instance count for top-view rosettes, with its measured error. An audit
line read "no instance leaf count"; half of that was wrong —
`measure_morphology()` has reported a skeleton-based `leaf_count` since 0.7.0 — and
half was right: nothing returned a region per leaf.

### Added

- **`count_leaves(session_id, min_distance=10, px_per_mm=None)`.** PlantCV's
  distance-transform watershed (`pcv.watershed_segmentation`) on the session
  mask: `leaf_count`, an `instances` table (id, area, centroid, bbox in
  full-frame pixels; area in mm² with `px_per_mm`), and the overlay with every
  instance outlined and numbered in fixed colours (PlantCV's own watershed
  palette is random). Same session, stale-image, isolation-worker, lineage and
  engine handling as `measure_morphology()`. No new dependency.
- **Its error is stated, not implied.** Against hand-annotated leaf counts
  (Aberystwyth Leaf Evaluation Dataset, CC BY 4.0) on a held-out tray, through
  `segment` → `refine(fill_holes, keep_largest)` → `count_leaves` at the default:
  −3.2 leaves mean error on 20 young rosettes (0 exact), −5.4 (MAE 7.9) on 13
  grown ones. Overlapping leaves merge and the annotation counts hidden leaves.
  `docs/EVAL.md` has the full table and `scripts/eval_leaf_count.py` reproduces it.
- **`min_distance` decides the count, so the response shows it.** Every result
  carries the count at half and at twice the value, and
  `min_distance_sensitive` fires when either differs by more than 30%. The
  default is PlantCV's and was not tuned; two scale-relative rules and h-maxima
  markers were tried and were no better than a fixed value.
- **`mask_has_holes`.** Pinholes in a thresholded leaf each add watershed
  peaks: 13 real rosettes read +9.6 leaves with them and −5.4 without. The
  advisory counts the holes and names `fill_holes`.
- **`multi_object_mask`** instead of a refusal: a rosette whose petioles fall
  below the threshold is several comparably sized objects, so refusing them (as
  `measure_morphology()` does) would refuse the ordinary case.
- **`min_distance` is bounded by the mask.** A value above the mask's own
  extent is refused before anything is sized by it. Found in review of this
  PR: the zero ring and skimage's peak footprint both grow with the square of
  `min_distance`, so `200000` asked OpenCV for 1.9 TB from one tool argument.
- Two real rosette crops with their leaf annotations as fixtures
  (`tests/fixtures/aberystwyth/`, source and licence beside them), chosen before
  any count was read.

### Fixed

- **A leaf near the photo's edge is no longer dropped by the watershed.**
  skimage's `peak_local_max`, which PlantCV calls with its defaults, discards
  every peak within `min_distance` of the array border. Found because the
  "no peak in a non-empty mask" refusal, written as unreachable, was reached: a
  lone 70×24 ellipse in a tight crop returned zero instances at distance 30.
  `count_leaves()` runs the watershed inside a ring of background wider than
  the distance. Calling `pcv.watershed_segmentation` directly still has the
  behaviour.

- **The test suite left an isolation worker alive at session end.** Invisible
  to a plain `pytest` (the interpreter exit kills daemon children), fatal to
  the nightly mutation run: mutmut runs the suite in-process for its stats
  pass, so the leaked worker became mutmut's own child, and when it exited
  mid-run mutmut's reaper met an unregistered pid and aborted (`KeyError`,
  4,233 of 8,576 mutants checked; reproduced locally at 3,292 of 8,669).
  `tests/conftest.py` now shuts the shared worker down at session end and
  turns the run red if any spawned worker is still alive, naming its pid.
  Control: with the shutdown disabled the check catches the live worker.

## [1.13.1] — 2026-09-03

The findings the 1.12.0 panel raised that 1.13.0 named but did not close.
Every one reproduced here first.

### Fixed

- **The write refusal could be walked past with a symlink.** `output_path` was
  resolved TWICE — once by the early refusal and again by `check_readable`
  after the calibration — and it is the second value that gets written.
  Retargeting a parent symlink in that window left the early verdict stale and
  put the correction inside the checkerboard directory with the guard silent
  (reproduced: `corrected.png` appeared among the calibration frames). The
  early check stays, for a fast named refusal before the expensive work; a
  binding check now runs on the path actually about to be written. Same split
  as `check_readable` and `check_open_fd` in `paths.py`.
- **Directory identity is asked of the filesystem, not of the spelling.** The
  refusal compared realpath strings, so a path that resolves to the same
  directory without matching as text slipped through — a case-insensitive
  filesystem (macOS APFS by default, where realpath resolves symlinks but does
  not case-fold), a bind mount, a second path to the same inode. It now
  compares `(st_dev, st_ino)`. On Linux this is equivalent to the string form
  for every case reachable in a test, so it is a defensive change, said plainly
  rather than dressed up as a reproduction.
- **The calibration cache is bounded** (32 entries, least-recently-used
  evicted). Keying on directory CONTENT means every edit mints an entry and
  orphans the old one, so a server watching a directory that grows never
  stopped accumulating, each entry holding its own `frames_used`.

### Documented

- **The drop rule can make a two-fault set much worse, and the figure that
  justified keeping it was scoped to one fault.** The 28-of-32 sweep behind
  "dropping earns its place" faulted a SINGLE view per set. Sweeping every pair
  of 2%-sheared views through six- and eight-view sets, ten pairs come out
  worse with the rule than without — 152 px against 79, 315 against 7, 1409
  against 123 — and in nearly every one an honest view is dropped while both
  faulty views stay. Every such drop is the influence test at 5–7 sigma and the
  residual test never fires, so requiring both would not fix it: the legitimate
  single-fault catches are influence-only too. The mechanism is masking — two
  faults that agree with each other bend the camera and leave a TIGHT remainder
  when the honest view is removed, which is exactly the signature the rule
  reads as guilt. Leave-one-out breaks down at one outlier; separating two
  needs a high-breakdown fit (consensus over random subsets) rather than one
  leave-one-out from the contaminated whole. That is a redesign of the drop
  loop and is not attempted here. Pinned by a test so the limit is measured
  rather than described, and the guide now tells users not to read
  `frames_outliers` as an accusation when two frames may be bent.

## [1.13.0] — 2026-09-02

Findings from an independent panel audit of 1.12.0 — five judges, all
answering, four rebutting — plus probes run on the live code before any judge
reported. Every load-bearing claim was reproduced here before it was fixed.
The theme: a guard that judged the wrong quantity, and a statistic that a user
could improve without improving anything real.

### Fixed

- **Re-saving the same frames no longer buys a calibration.** The duplicate
  guard keyed on FILE BYTES, so one photograph written at four PNG compression
  levels was four byte-distinct files that decode to the same picture — and
  the fit's uncertainty falls as the square root of the frame count, which is
  precisely the loophole that guard exists to close. Measured: six frames of a
  ±7° two-axis set are correctly REFUSED as leaving the focal length
  undetermined; the same six rasters at four zip levels each were ACCEPTED at
  2.06%, silently, with the correction 111.2 px wrong. No adversary is needed —
  any pipeline that re-encodes produces this by keeping both copies. Frames are
  now counted as one when their DECODED PIXELS match, whatever the file is
  named or how it was compressed.
- **A weak set can no longer silence the looseness warning by growing.**
  `focal_uncertainty` is a precision statistic: it falls as roughly 1/√N
  whatever the geometry, so against a fixed threshold more frames of the same
  weak angle bought silence. Measured on ±7° about two axes over three seeds:
  six views 3.85% and warned with the correction 111 px wrong, twenty-eight
  views 1.69% and SILENT with it still 44 px wrong — and on one draw the
  correction DEGRADED from 38.7 px to 52.8 px while the number fell 3.35% to
  1.40%. That is the disease that killed 1.10.0's conditioning gate, in its
  replacement. The warning now judges the per-view quantity (the ratio times
  the square root of the views used), which does not move when frames are
  added: sound sets measure 0.7–3.9 there, weak ones 6.7–14.5. The REFUSAL
  keeps the plain ratio deliberately — it asks whether the focal length is
  determined at all, and under the per-view form a catastrophic set ranks below
  a merely weak one. The reported number is unchanged; only the decision to
  speak.
- **The drop rule's floor is the same correction error at every resolution.**
  It was defended as "0.45 px per 0.1%, so half a percent is about 2 px" —
  measured on the 640×480 fixture and then frozen as a dimensionless ratio,
  while the pixels it defends scale with the frame. Measured: 0.48 / 0.96 /
  1.95 / 3.01 px per 0.1% at diagonals 800 / 1600 / 3240 / 5000, linear in the
  diagonal, so the same 0.5% was worth 2.4 px on the fixture and 15.0 px at
  12 MP — six times its own justification, excusing bad views in exactly the
  frames a modern camera produces (the real-camera set of 1.12.0 was 5 MP,
  where it excused 9.7 px). The floor is now stated in pixels of applied
  correction and derived from the frame's diagonal, as `_rms_fraction` has
  always done for residuals.
- **Each focal axis is judged against its own focal length.** Both standard
  deviations were divided by `fx`, which is right only when the pixels are
  square; the comment said so and nothing enforced it. On an anamorphic lens or
  an anisotropically resized image the `fy` reading was off by exactly `fy/fx`
  (measured on a 300/600 camera: 0.40% reported against 0.20% true),
  overstating when `fy > fx` — a false refusal — and understating when
  `fy < fx`. Identical to the old reading whenever `fx ≈ fy`.

### Documentation

- **README promised a refusal that 1.11.0 withdrew.** "What it refuses" still
  said checkerboards tilted ±7° put the corrected image 391 px wrong and were
  refused. 1.11.0 withdrew both the refusal and the number — 391 px was an
  artifact of the cold-start wrong basin it eliminated — and the repo's own
  test asserts that set is now accepted with the correction 16 px right. The
  guide was updated at the time; the README, which is also the PyPI front page,
  was missed.
- `frames_skipped`, added in 1.12.0, was missing from the guide's warning-code
  table; it appeared only inside a worked example. It is the code a user is
  most likely to meet, since it fires whenever any file in the checkerboard
  directory is not a usable board.
- The guide credited the drop rule with refusing two bad views among four. It
  does not: the influence test needs five views and the residual test does not
  separate them — what refuses that set is the uncertainty of the fit they
  produce. The outcome was right and the mechanism named was not.
- The guide still said the influence rule fires above a 3% focal shift, which
  1.11.1 had lowered to half a percent; that sentence is now stated in pixels
  of applied correction, per the floor change above.

### Documented

- **The small-set wrong-view drop, investigated and deliberately left alone.**
  On a small set the view the drop loop removes is often not the guilty one:
  six views with one sheared 5% score the honest view at 11.0 sigma against
  the sheared view's 7.8. Measured over 32 faulted sets against the same sets
  with the influence rule off, dropping is still worth doing — 28 of 32 drops
  improve the correction, several three to ten times over, and 6 of the 7
  drops that removed an honest view still improved the answer because the loop
  goes on to drop the guilty view too. Four sharper rules were measured and
  none beat it: a robust reference (the median of the leave-one-out fits
  rather than the all-views fit), the cross-validated residual of the held-out
  view, a lower focal-uncertainty advisory, and treating a drop that loosened
  the fit as suspect. The limit underneath is that a mildly bent board is
  absorbed by the camera model, so rms and focal uncertainty stay reassuring
  (0.42–0.74 px, uncertainty as low as 0.46%) while the correction is 27–38 px
  wrong. Recorded on the drop loop and in the guide, with the remedy that
  actually works: more views, more varied tilts, a rigid board.

## [1.12.0] — 2026-09-02

The first real-camera dogfood of the calibration stack since 1.8.0: nine
photographs of a hand-held checkerboard through `correct_lens_distortion`,
with every claim below measured on them rather than on the synthetic fixture.

### Fixed

- **The correction is no longer written into the checkerboard directory.**
  Every file in `checkerboard_dir` is read as a calibration frame and the
  cached calibration is keyed on that directory's contents, so a correction
  written there was offered back to the next calibration: on a real run the
  tool's own `<image>_undistorted.png` came back in `frames_skipped`, caught
  only by the majority-size rule because that correction happened to crop. A
  correction that cropped nothing would have been fitted as a distorted view
  of the camera that produced it, and even when skipped it changed the
  directory's digest, so every image of a batch refit from scratch (3.7 s per
  call on these frames) instead of reusing the cache. The write is refused
  with the reason and nothing is written; pass `output_path` outside the
  directory. Refused rather than filtered by name, which would leave the
  directory a sink for anything renamed.
- **A skipped frame is named whatever the view count.** Skips were reported
  only inside the `thin_calibration` advisory, which fires below five used
  frames: a real set left `bad_checkerboard.png` out of an eight-view
  calibration and said nothing, while every outlier drop was announced. A new
  `frames_skipped` warning names them and points at the likely causes — the
  corner counts, a frame that does not decode, a frame of a different size.
- **The wrong-corner-counts refusal echoes the counts as they were given.**
  Asked for `row_corners=9, col_corners=6` it read "6x9-inner-corner",
  transposing the caller's own arguments while telling them to check those
  arguments.

### Changed

- The guide's worked example is re-measured under 1.11.1: the PlantCV
  tutorial set now keeps seven frames at rms 3.1, not eight at 3.7. The frame
  1.11.1 added to the drop list is independently the most warped board in the
  set (10.7 px of residual bow after correction, against 2.4–5.5 px for every
  frame kept), and dropping it moves the applied correction by nothing
  visible — 4.858 px of mean residual bow against 4.860 px.

## [1.11.1] — 2026-09-02

The one design question left open by mutation round 14, measured and decided.

### Fixed

- **A bad view was excused by the size of the set it was in.** A view that is
  wrong but self-consistent — a bent board, a rolling-shutter frame — is
  caught by its influence: refit without it and the focal length moves far
  more than the fit's own uncertainty allows. That test was ANDed with an
  absolute floor of 3% on the shift, and a leave-one-out shift shrinks as
  views are added while its sigma barely does. One view sheared 5% moves the
  focal length 15.9% at 6.7 sigma among eight views and 2.5% at 4.8 sigma
  among fourteen, so the floor excused it in the larger set: kept, the
  correction 28.7 px wrong, against 8.1 px once dropped. The floor now stands
  at half a percent, the point below which a shift cannot move the applied
  correction by 2 px (measured on the fixture: 0.45 px per 0.1% of focal
  length). Swept over 52 sets at seven floors it was the only outcome the old
  floor decided, and over 203 views of 22 sound sets it protected none of
  them — not one reached 4 sigma at a shift under 3%, so nothing that was
  kept before is dropped now.

## [1.11.0] — 2026-09-01

Findings from an independent panel audit of 1.10.1 (five judges, all
answering; the rebuttal round did not run — the combined reports exceeded
the judges' argument limit), every load-bearing claim reproduced on the live
code before it was fixed, and three findings made while reproducing them.
The theme this time: a statistic that measured the fit's opinion of itself,
and a fit whose opinion was formed from a wrong start.

### Changed

- **The calibration is started from several focal lengths and the lowest
  residual kept.** OpenCV's initial estimate ignores distortion; on this
  module's own fixture it puts the focal length at 1356 for a true 400, and
  from there the optimiser can settle in a wrong basin — a camera with a
  residual a few times the right one and nothing downstream to tell it is
  wrong. Thirteen of the fixture's fourteen honest views calibrated to
  fx 780 (k1 −1.96, rms 1.8 px, conditioning 9.9, no outlier) with the
  correction 272 px wrong; 41 of its 91 twelve-view subsets did the same.
  Every one recovers the camera from a start at the frame width. The
  one-sided 10/20/30° set 1.10.0 documented as an open limit ("fits fx 670
  under the rms advisory; no statistic separates it") was this: from the
  better start it fits fx 393 at a LOWER residual. So were the "weakly
  conditioned" sets 1.10.0's gate was derived from (±7° about one axis:
  fx 337 cold, 392 warm, correction 16 px) and 1.9.0's "two orientations
  repeated four times fits fx 883". Closed, and the claims withdrawn.
- **The conditioning gate is withdrawn; the fit's relative uncertainty on
  the focal length is judged instead.** fx uncertainty per pixel of rms
  refused a ±5° one-axis set whose correction was 8 px right (87), refused a
  sound three-view set whose correction was 2.5 px right (23), and passed a
  ±7° two-axis set whose correction was 54 px wrong (20.0) — measured with
  the fit started properly, it separates nothing. What can be said honestly
  is the fit's own uncertainty on the focal length as a fraction of it
  (`focal_uncertainty`, replacing `focal_conditioning` in the response):
  above 4% the calibration is refused as undetermined (two mis-detected
  views of four 4.9%; ±3° about one axis 12%); above 2.5% the new
  `focal_length_uncertain` warning says how loose it is (±7° about two axes
  3.6%, correction 54 px; the PlantCV tutorial set 0.4%). A standard deviation that is not a
  number is refused rather than compared (`nan > 20` was False).
- **Views are dropped one at a time, against the other views, for two
  reasons, and named with the reason.** 1.10.0 judged every view once
  against a whole-set median and refitted once: two bad views of four
  inflated the median so neither stood out (fx 359, correction 1462 px,
  silent); after the one refit a newly exposed outlier stayed. And a view
  can be wrong and still fit — a bent board, a rolling-shutter frame — its
  corners consistent with SOME camera, so the optimiser compromised (one
  view sheared by 5% among eight: fx 459, correction 111 px, the view's own
  residual 1.7× the median, every gate quiet). Now: a view whose residual
  stands above three times the OTHERS' median and 0.25% of the diagonal, or
  which, left out, moves the focal length by more than 3% and more than
  four times the uncertainty of the fit made without it (a wrong view
  disagrees with a tight remainder; an informative one leaves a loose
  remainder that says so), is dropped, the camera refitted, and
  the test repeated; each `frames_outliers` entry carries its reason, and
  the warning quotes the median the decision was made against, not a later
  one. The whole-set "meaningless fit" refusal now comes AFTER this, so one
  grossly mis-detected frame is named and dropped instead of the whole set
  being sent back to the camera. Only where there are enough views to have
  "others": four for the residual test, five for the influence test.
- **The orientation count is a packing, not a chain.** 1.10.0 made "within
  5° count as one" transitive, and a board swept smoothly through 40° in 4°
  steps — a phone video of a nodding board — became ONE orientation and was
  refused (every judge; the same corners calibrate to 1 px). Orientations
  more than 5° apart are now counted in an order fixed by the set itself, so
  the verdict still does not depend on filenames and a sweep counts every
  5° of it. Judged before views are dropped, so a set that never had the
  geometry is refused for that reason and not for what the drop loop made
  of it, and again after.
- **Byte-identical frames count once** (`frames_duplicates`, warning
  `duplicate_frames_ignored`). Eight copies of a weak set passed a gate the
  set itself failed: copies add no geometry and shrink every reported
  uncertainty by the square root of their number.
- **The extent remedy counts every component it removes.** `fill_size`
  deletes every component under it, not only the far ones; the message
  said "1 other far component" on a fixture whose remedy also deleted an
  interior 400-px component. It now counts them all and says to check the
  overlay for plant material among them.

### Fixed

- **Read roots from the environment could be re-pointed between the two
  checks.** `PLANTCV_MCP_ROOTS` was resolved on every call: rename the root
  directory, plant a symlink to outside at its name, and both the check on
  the name and the check on the opened descriptor resolved to outside
  (reproduced: outside bytes read). `--root` always snapshotted; the
  environment form now does too.
- **Every write failed on a platform without a descriptor-path facility,
  roots or not.** The directory binding asked the kernel unconditionally,
  so wherever `/proc` and `F_GETPATH` are absent the one writing tool
  failed with a message telling the user to run without roots — which they
  were — while the guide called the guards "inert" there. Without roots
  there is nothing to verify against and the write proceeds; with roots the
  refusal stands; on Linux and macOS the swap guard is unchanged.
- **The no-hard-link fallback could leave a truncated output that blocked
  every retry.** Where `os.link` is refused (FAT/exFAT), 1.10.0 wrote into
  the final name directly; a crash mid-write left partial content that the
  next call refused as "already exists". The name is now claimed empty and
  the fully written temp swapped over it.
- **A FIFO, socket or device present at a member's name from the start
  vanished from the accounting**; only one swapped in after the check was
  named. Both are named skips now; subdirectories are still not frames.
- **An `output_path` that is a directory** was refused as "already exists.
  Pass a new path"; it is now told what it is.
- **The conditioning refusal printed fx's uncertainty even when fy's was
  judged, in the wrong unit** — moot, the gate is gone; the new refusal
  prints the judged quantity.

### Documentation

- README and this changelog said the corrected image was "refused if the
  name exists"; that is true of an explicit `output_path` only — the
  derived `<image>_undistorted.png` is deliberately replaced. Said so.
- The guide's tutorial example quoted a post-refit median (2.8) beside a
  decision made against a pre-refit one (4), and a conditioning of 4.6
  beside a source comment saying 3.5; both numbers are gone with the
  statistic, and the example now quotes the reason string the tool emits.
- "Every read asks the kernel where the opened descriptor lives" holds with
  read roots configured; the guide says so. The hidden `.partial` sibling a
  crash can leave is documented.

## [1.10.1] — 2026-09-01

Documentation only; no behaviour change. Released so the PyPI project page
carries the current README (PyPI captures it at upload). Every README claim
was checked against the 1.10.0 source.

### Fixed

- **README said the server only reads.** Since 1.8.0 `correct_lens_distortion`
  writes one file — the corrected image, next to its input or at
  `output_path`, under the same roots, refused if the name exists, never
  through a symlink. The Security section and the `--root` help text now say
  so; the guide already did.
- **`outlier_frames_dropped` (1.10.0) was missing from the guide's warning
  reference table**, and the README's "all 35 warning codes" was one short.
  The row is added; the README no longer quotes a count that has drifted
  twice.
- **The "verbatim" `segment()` response** lacked the `color_correct` key
  present since 1.6.0.
- **Colour correction and the lens-calibration refusals were absent** from
  the README. `color_correct` / `exclude_color_card` are introduced beside
  the typical loop; "What it refuses" gains the weakly-determined calibration
  (measured ±7° set, 391 px wrong at the corners) and the missing colour
  card; the guide link list gains real-world units, lens correction and
  colour correction.
- **The license badge linked a relative `LICENSE`**, broken on PyPI where the
  README is the front page.

### Changed

- **Zero-install path first**: `uvx plantcv-mcp` in the install, `claude mcp
add` and JSON examples; pip and from-checkout forms follow. `--no-isolate`
  and both environment variables are listed.
- The request that produced the example response is shown beside it; the
  cyan-outline explanation follows the images instead of preceding the point;
  the lens tool row names `output_path`; a "Citing it" line points at
  `CITATION.cff` and the Zenodo DOI.

## [1.10.0] — 2026-09-01

Findings from an independent panel audit of 1.9.0 (five judges, all
answering, plus a rebuttal round), every load-bearing claim reproduced on the
live code before it was fixed, and one finding made while reproducing them.
The theme again: a guard or a test that proved less than its name said, and
a check made on a name rather than on the thing the name pointed at.

### Changed

- **Calibration refuses views that leave the focal length undetermined.**
  Three distinct orientations was the floor 1.9.0 required, and it is not
  sufficient: a board tilted −7/0/+7° about one axis at fourteen spread
  positions passed the count, 48% coverage and an rms of 0.03% of the
  diagonal, and calibrated to fx 334 against 400 with the applied correction
  391 px wrong at the corners. The statistic that separated every such set
  from every set that recovered the camera is the calibration's own
  uncertainty on fx per pixel of reprojection error (weak sets 28–52; sound
  synthetic sets 4–22; the PlantCV tutorial set 3.5); above 20 the fit is
  refused, naming the number. The 1.9.0 claim that three orientations was
  "the floor at which every measured set recovered fx within 1%" is
  withdrawn; `focal_conditioning` is reported.
- **A frame that fits far worse than the others is dropped and named.** The
  per-view reprojection errors the optimiser already computes were never
  looked at. On PlantCV's own tutorial set one frame sits at 37 px against a
  median of 4: it moved the focal length by 13% and the set's rms from 13.1
  to 3.7 px — three releases described that set as "fitting at 13 px", and
  it was one bad frame. A synthetic set with three such frames "calibrated"
  to fx 612 with the field 2814 px wrong at rms 1.6 (generic advisory only).
  Frames above three times the median AND 0.25% of the diagonal are dropped
  by name (`frames_outliers`, warning `outlier_frames_dropped`) and the
  camera refitted; dropping below three usable frames refuses, naming them.
- **The orientation count is order-independent.** Greedy packing counted
  the tilts 0/4/8/12/16° as three orientations or two depending on which
  filename sorted first; "within 5° count as one" is now transitive, so the
  verdict is a property of the set.
- **The extent remedy's `fill_size` clears every far component.** It came
  from the one named offender: a 100-px speck outranked a 400-px blob on the
  same axis and "fill_size above 100" left the warning firing on the blob.
  The threshold is now the largest component overhanging a triggering axis,
  and the message says how many it removes.

### Fixed

- **Containment was checked on a name and the file was opened by name.**
  `O_NOFOLLOW` guards the last path component only: renaming the
  checkerboard directory and planting an outside symlink at its name between
  the check and the open read outside bytes into the digest and the
  calibration (reproduced), and the same swap on the output's directory sent
  the corrected image over an outside file (800 → 79 bytes). Every read now
  asks the kernel where the opened descriptor lives (`/proc/self/fd`, macOS
  `F_GETPATH`) and checks THAT against the roots; every write is made
  relative to a directory descriptor opened once and verified. 1.9.0's
  "bound to the checked path, never follows a link" described the last
  component only.
- **A member replaced by a FIFO hung the server.** The open blocked inside
  `open(2)` waiting for a writer, so the promised named skip never came.
  Files are opened non-blocking and only a regular file is read.
- **The whole-field oracle tested a field the tool does not apply.** Both
  maps were built at the true camera's output matrix; `undistort_image`
  builds it from the recovered calibration. On the weakly-conditioned set
  above the oracle read 139 px where the applied field was 391. The test now
  builds both maps at the recovered output camera and checks that camera
  against the true one. Its docstring's "within 10 px everywhere" was the
  95th percentile; the worst pixel is held to 25.
- **Explicit `output_path` failed on filesystems without hard links.** The
  exclusive write depended on `os.link`, which FAT/exFAT camera cards refuse
  with a raw `EPERM`. Where no hard link can exist none can squat either:
  the name is created exclusively instead.
- **A stale temp file blocked every later write with the wrong message.**
  The temp name was `<path>.<pid>.partial`; a crash residue met after PID
  reuse failed `O_EXCL` and the server reported "output_path already
  exists" about a file that did not. The temp name is random.
- **A dangling symlink at `output_path` was followed.** The name was
  resolved before `write_image` judged it, so the link's target was created
  and reported. The caller's spelling is judged first.

### Documentation

- A lens whose distortion genuinely needs the sixth-order term k3 is
  corrected to fourth order only, the error growing toward the corners
  (measured: a true k3 of 0.1 calibrates at rms 0.34 px with no warning and
  the applied correction 77 px wrong), and nothing in the residuals can tell.
  The guide says so, and the test suite pins it as the limit it is.
- "Exact where boards were" is now "fitted"; `board_coverage` is the corner
  grids' footprint, a little less than the boards'. The guide names the
  platform assumption: POSIX file semantics; with read roots configured on a
  platform that cannot report a descriptor's path the server refuses to read
  rather than read unverified. The security section no longer says "no
  writing": the corrected image is the one write.

## [1.9.0] — 2026-09-01

Findings from an independent panel audit of 1.8.2 (three judges answered
across two runs, plus a rebuttal round), every load-bearing claim reproduced
against the code before it was fixed. The theme, once more, was a guard or a
test proving less than its name said.

### Changed

- **Calibration refuses fewer than three distinct board orientations.** The
  1.8.1 pose gate measured corner displacement from the first frame, which
  detects copies and nothing else. Measured on the synthetic camera with the
  gate disabled: eight positions of a board facing the camera "calibrated" to
  fx=228 (true 400) at rms 0.19, depth changes to 333, in-plane rotations to
  314 at rms 0.074, and four copies each of two poses to fx=883 — every one a
  plausible, wrong camera. Zhang's method is determined by the board's angles;
  the calibration now counts distinct orientations from its own rotation
  vectors (poses within 5° count as one) and refuses below three, the floor at
  which every measured set recovered fx within 1%. Copies are the
  one-orientation case, so the corner-spread gate is gone.
- **k3 is no longer fitted.** The recovery test asserted fx, cx and k1 and
  passed while the correction FIELD the tool applies was 659 px wrong at the
  frame corners: a free k3 (−0.16) was fitted from the 24% of the frame the
  boards covered and folded the polynomial over outside it, and a wider set
  drove the free fit to fx 655, k3 −5.4. With k3 fixed the same sets recover
  k1 and k2 to the second decimal and the field holds within 10 px
  everywhere; the real fisheye set loses 0.1 px of rms and sheds a k3 of −44
  that had turned a fifth of the frame into voids (crop 0.39 → 0.19). The
  test now checks the whole field (`initUndistortRectifyMap` against the
  declared camera), the fixture's boards cover 48% of the frame, and the
  real photo's centre plant changed corrected area by 34% between the two
  models — which is what `high_reprojection_error` has been trying to say.
- **Fit thresholds are fractions of the frame diagonal.** The same geometric
  fit scaled 8× crossed the 5-px advisory and the 100-px refusal on
  resolution alone. `high_reprojection_error` now fires above 0.15% of the
  diagonal and the meaningless-fit refusal above 3% (identical behaviour at
  the tutorial set's resolution: 13 px of 3461 is 0.38%), and the message no
  longer claims residual distortion "of that order remains" — reprojection
  rms is the fit at the corners, not a bound elsewhere.
- **`board_coverage` is reported, and `low_calibration_coverage` fires under
  40%.** The model is exact where boards were and extrapolated everywhere
  else; measured, 24% coverage left the corners 31 px wrong even with k3
  fixed, 48% held them within 10 px, and the tutorial set covers 72%.

### Fixed

- **Mirrored frames were documented as harmless; they are a limit.** 1.8.2's
  "mirrored sets recover the same camera" held only because the fixture is
  centred with no tangential term. For a camera with cx=285 and p2=0.012, an
  all-mirrored set recovers the reflected camera (consistent, so mirrored
  scenes correct correctly), but a set with SOME frames mirrored returns
  cx=319 — a camera that is neither — at rms 0.35, and nothing in the
  calibration can tell. The docs say so and the test pins that, not the
  symmetry.
- **EXIF-oriented frames were refused as a resolution mismatch.** Calibration
  decoded with `IMREAD_GRAYSCALE`, which honours the orientation tag; scenes
  decode with `IMREAD_UNCHANGED`, which does not, so identical bytes were
  640×480 on one path and 480×640 on the other. Both paths now read the
  stored raster.
- **Checkerboard members could be swapped after the containment check.**
  `check_readable`'s resolved path was discarded and the original spelling
  reopened; a member replaced by an outside symlink in between was read and
  calibrated. The open is bound to the checked path and never follows a link
  (a swapped member becomes a named skip).
- **A hard link at the derived output was truncated.** `O_NOFOLLOW` guards a
  symlink at the name, not a hard link sharing the inode: a hard-linked
  `scene_undistorted.png` sent the correction into the linked file (800 →
  79 bytes). Images are now written to a fresh sibling (`O_EXCL`) and the
  directory entry is linked (explicit path; atomic refuse-if-exists) or
  replaced (derived path) — operations on the name that never write into an
  existing inode. Symlink and hard-link squatters are refused by name with
  the reason.
- **The extent advisory could name a bystander and prescribe a useless
  remedy.** Offenders were ranked by raw overhang on any axis: a 1-px speck
  stretching WIDTH to 1.20× (below threshold) outranked the 16-px blob that
  took HEIGHT to 1.7×, and "fill_size above 1" could not clear the warning.
  Candidates are now scored on the axis that actually crossed, relative to
  that axis's extent.

### Documentation

- `residual_void_px` counts void and void-blended border pixels, not only
  black ones; the guide and the `distortion_voids_remain` message say so.
- The 1.8.2 entry's "rms 0.13" was a measurement; the test asserts < 1.0.

## [1.8.2] — 2026-09-01

A correction to the record, found while closing a loose end from mutation
round 11. No tool behaviour changed.

### Fixed

- **The lens test fixture had no camera, so "against a true 400" was never
  true.** Checkerboard views were synthesised by arbitrary 2-D homographies,
  and a set of homographies implies its own intrinsics: the pristine fixture
  calibrated to fx=217, cx=386, not the fx=400, cx=320 its distortion model
  used. The 1.8.1 entry's "fx=224 against a true 400" — repeated in the
  `lens.py` docstring and the guide — compared against a camera that did not
  exist (224 is roughly what a GOOD set returned). Views are now rigid poses
  projected through the stated camera, the suite asserts the calibration
  RECOVERS it (fx/fy within 2%, principal point within 3 px, k1 within 10%,
  rms 0.13), and the duplicate-pose claim is re-measured against that truth:
  with the refusal disabled, ten copies of one pose calibrate to rms 0.19
  with fx=252 and k1=-0.24 — still a low-rms wrong model, so the refusal
  stands, now with numbers that mean something.
- **Mirrored checkerboard frames are documented as harmless, not guarded.**
  Investigated as a candidate defect (half-mirrored views fit the OLD fixture
  at fx=131): with a real camera, all- and half-mirrored sets recover the
  same intrinsics, because a mirrored board is the same board seen from
  behind and `findChessboardCorners` canonicalises corner order. The apparent
  defect was the old fixture's off-centre implied principal point reflecting.
  Pinned by a test so no mirrored-frame guard gets added for it.

## [1.8.1] — 2026-08-31

Findings from an independent panel audit of 1.8.0 (five judges in full plus a
rebuttal round), every load-bearing claim reproduced against the code before
it was fixed.

### Fixed

- **A wrong-resolution image was silently garbled.** Camera intrinsics are in
  pixels at the calibration frames' resolution; a 1280x960 image through a
  640x480 calibration came back as a 49x127 crop with no warning. The frame
  shape is now part of `LensCalibration`, and a mismatched image is a typed
  `CalibrationResolutionMismatchError` naming both sizes.
- **The "all-valid" crop contained fabricated pixels.** OpenCV's alpha=1 ROI
  is approximate: on the test camera model its crop retained 566 synthesized
  black pixels, and on the real fisheye photo it also over-cropped (58% of
  the frame removed where 39% suffices). The crop now comes from a real
  validity mask — a white frame remapped through the identical transform —
  cut to the largest fully-valid rectangle; `residual_void_px` reports any
  remainder, and the degenerate path no longer claims "No void crop was
  needed" while voids remain.
- **Garbage calibrations were accepted.** Ten copies of one pose
  "calibrated" — in one reproduction to rms 5.95e10, in another to rms 0.125
  with fx=224 against a true 400 (a LOW-rms wrong model no error gate could
  catch). Duplicate poses are now refused by a corner-spread check,
  non-finite or absurd fits are refused outright, and an honest
  `high_reprojection_error` advisory fires above 5 px rms (the real tutorial
  set runs at 13 and now says so).
- **Checkerboard members bypassed the read-root contract.** Only the
  directory was containment-checked; member symlinks pointing outside the
  configured roots were opened by the digest and the calibration, and one
  unreadable file crashed the digest outright. Every member now passes
  `check_readable`, unreadable files become named skipped frames, and the
  same bytes feed the cache digest and the calibration — which also closes
  the window where a directory mutated mid-call could cache one state's
  calibration under another state's digest. The digest serialization is
  length-prefixed: bare name||bytes concatenation had deterministic
  collisions.
- **The derived output path wrote through symlinks.** A pre-existing
  `<image>_undistorted.png` symlink sent the corrected image into whatever
  it pointed at (outside the roots included), and the explicit-path
  overwrite refusal was an exists-then-write race. Images are now written
  via `O_NOFOLLOW` (symlinks refused by name) and the explicit path via
  `O_EXCL` (atomic refusal).
- **The extent-inflation advisory missed elongated plants.** The union
  diagonal is dominated by a long axis: a 10x1000 plant plus a 1-px speck
  off its short axis inflated width 20x while moving the diagonal 1.02x —
  the exact silent-width failure the advisory exists for, rotated. Width and
  height are now compared separately (threshold 1.25, recalibrated so
  adjacent crumbs at 1.17 stay silent). The named offender is the component
  that stretches the extent furthest, not the biggest bystander; and with
  two or more major objects the remedy defers to `measure_regions()` instead
  of recommending `keep_largest`, which would have discarded a real plant.
- **`refine()` did not emit the advisory.** Its inlined guard list predated
  `minor_components_inflate_extent`, so the refined overlay said nothing and
  `measure()` then "suddenly" warned. The refine response now agrees with
  the trait table.
- **In-directory shape selection was lexical.** The first detected frame
  fixed the calibration size, so thumbnails sorting first hijacked it away
  from the full-resolution majority. The majority shape now wins, ties to
  the larger frame.

## [1.8.0] — 2026-08-31

Findings from the first lens-distortion dogfood: the released pipeline run on
the real PlantCV fisheye tutorial photo, then compared against the same photo
undistorted through PlantCV's own checkerboard calibration.

### Added

- **`correct_lens_distortion` — the fourteenth tool, and the first that
  writes.** Measured on the fisheye photo, distortion inflated the
  centre-frame plant's area 2.13x (width 1.69x, height 1.22x), shifted shape
  traits (eccentricity 0.56 → 0.76), and gave the same pot three different
  pixel scales (rim 1.73x, face height 1.31x, base 1.59x) — an anisotropic
  error no `px_per_mm` can compensate, whatever it is calibrated on. The tool
  builds a calibration from a directory of checkerboard photos and writes
  `<image>_undistorted.png` next to the input (an explicit `output_path`
  refuses to overwrite an existing file). It reports what
  `pcv.transform.checkerboard_calib` computes and discards: every frame as
  used or skipped by name, the rms reprojection error, and the valid-pixel
  ROI — the corrected image is cropped to it, because the remap otherwise
  fabricates black voids that a value threshold measures as objects. Fewer
  than three detectable boards is a typed `LensCalibrationError` (PlantCV
  crashes with a raw cv2 error on that directory, and "calibrates" from one
  frame without comment). Calibrations are cached on the directory's content
  digest, so a batch re-uses them. Advisories: `lens_corrected` (measure the
  corrected file; re-calibrate any scale on it), `thin_calibration` (<5
  frames), `distortion_voids_remain` (no valid crop exists).

### Fixed

- **A far-away speck silently corrupted the extent traits.** On the fisheye
  photo, a 1,818-px sliver in the opposite corner from a 458,078-px plant
  made `measure()` report width 2040 px (the true plant: 940), with
  longest_path, ellipse and convex-hull traits equally wrong — and
  `warnings: []`: `multi_specimen` needs a comparably-sized object,
  `frame_clipping` deliberately ignores minor slivers (1.6.0), and
  `noisy_segmentation` needs dozens of specks. New
  `minor_components_inflate_extent` advisory on every segmenter and measurer
  when non-major components stretch the union extent >10% beyond the major
  components' own, naming the offender and the `keep_largest`/`fill_size`
  remedy. Judged against the MAJOR union, so a genuine second plant
  (multi_specimen territory) does not trip it.
- **`marker_touches_crop_edge` only suspected polarity.** On a scene with no
  dedicated marker, the pot+soil+plant is one contiguous dark object; every
  crop through it touched the crop edge, and four plausible pot crops
  returned px_per_mm from 10.8 to 18.1. The warning now also names this
  case: when the object continues beyond the crop there is no isolatable
  marker, and traits should stay in pixels.

## [1.7.0] — 2026-08-30

Findings from an independent panel audit of 1.6.0 (six judges in full with a
rebuttal round; one lost to our harness), every one reproduced against the code
— and the central one on the real beans photo — before it was fixed.

### Fixed

- **The card exclusion missed the card.** 1.6.0 padded the detected chip
  region by "the median chip extent" — which was PlantCV's fixed 20-px sample
  circle, ~41 px whatever the chips measure. On the real beans photo (chips
  ~200 px) 32,093 px of chip material lay outside the exclusion and five card
  components of up to 13,678 px were still measured as plant; the 1.6.0
  "eleven major objects" included one of them. The region is now a rotated
  rectangle around the detected chip lattice, one chip pitch (the median
  centre-to-centre distance) beyond the outer chips: on the same photo the
  residual is 0 px and no bean pixel is touched; the fixture card at 180-px
  chips is covered; and a card rotated 30° no longer takes 18% bench with it
  (an axis-aligned box zeroed a plant in its corner triangle).
- **An incomplete card was accepted.** PlantCV verifies that every chip it
  finds holds one grid centre, not that every centre has a chip, so erasing
  one interior chip "corrected" the image with every pixel shifted by ~19
  levels (max 127). `correct_color()` now runs the detect → sample → fit
  pipeline itself (one detection instead of two, which also closes the
  unwrapped second call) and reads each chip back against its reference
  after the fit: a chip more than 0.45 (0–1 RGB units) off refuses the image,
  naming the chip. Complete cards — the fixture, the CameraTrax card, the
  maize photo's card, the booth X-Rite — read ≤ 0.3; the erased chip 0.6.
- **`refine()` grew the plant back into the card.** The session kept only
  `color_correct`; a `dilate(ksize=101)` on a plant beside the card put 5,990
  px inside the card region and `measure()` sampled them as plant. Sessions
  now carry the card polygon and the exclusion is an invariant: `refine()`
  re-applies it (with a `color_card_excluded` note when an op grew into the
  card) and `measure()` repeats the advisory the trait table had lost.
- **Background islands measured as plants under a grid.** The ≥ 2-cell
  coverage demotion assumed an inverted background is one object spanning
  every cell; dark dividers cut it into one island per cell, 96% of the frame,
  and both rows measured. A cell whose object fills ≥ `CELL_BACKGROUND_COVERAGE
= 0.85` of it, in a mask that covers most of the frame, is withheld as
  `probable_background` (the fullest real cells are 0.19–0.51 of their cell,
  the dense fixture 0.72; the islands 0.90–0.96).
- **A fine grid laundered a noisy mask.** `components ≤ 4 × cells` scales with
  the grid: the calibrated noisy scene, refused under 1×2 and 2×2, was measured
  under 4×4 (13 "plants") and 10×10 (44). A cell holding several comparable
  specks in a mask that is texture overall falsifies the grid's claim that
  each cell is one plant: such cells are withheld as `noise_cluster` and the
  image is refused as `noisy_segmentation`. The late-germination plate and the
  split-plants tray have no such cell and still measure.

### Added

- `exclude_color_card` on `segment()` and `measure_images()`: keep the card out
  of the mask without correcting colours (raises when there is no card).
  Excluding the instrument and calibrating colours are independent choices,
  and an unattended batch that does not need comparable colours must not
  measure the card either.

### Documented, by design

- `frame_clipping` still misses a clipped specimen under 0.25× the largest
  interior one (and `multi_specimen` is silent for it too); the advisory is
  about specimen-scale clipping. A second, differently sized card that
  PlantCV's chip-size filter drops is not excluded. With neither flag the
  server never looks for a card.

### Tests

Eight new, each watched red on the 1.6.0 code (one via the old tuple API);
the card-region test now asserts a polygon. 319 tests.

## [1.6.0] — 2026-08-30

Findings from the first real-photograph run of `calibrate_scale_from_marker`
and colour correction (a CameraTrax 24ColorCard beside eleven kidney beans, an
X-Rite ColorChecker in an imaging booth, a card half-occluded by a cucumber
leaf), each reproduced against the code before it was fixed.

### Changed

- **The detected colour card is excluded from the measured mask.** On the real
  beans photo, `color_correct=true` detected the card, corrected the colours —
  and then measured the card: its warm chips merged into the largest object in
  the scene (254,571 px), which suppressed `multi_specimen` (the eleven beans
  all read as minor beside it) and dominated the group traits — `measure()`
  returned a 727,848-px "plant" spanning the frame with only `frame_clipping`
  warned, and the batch row came back `measured: true`. The card the
  correction just located is the instrument, not a specimen: its region
  (detected chip extent, padded by the median chip size) is now removed from
  the mask before any diagnostics, in `segment()` and `measure_images()` both,
  with a `color_card_excluded` advisory saying how many pixels went. On the
  same photo the eleven beans are now the eleven major objects and
  `multi_specimen` fires. A mask that is empty after exclusion is refused as
  `empty_mask` — everything the threshold selected was card. With
  `color_correct=false` the server never looks for a card; the guide now says
  to keep cards out of the frame or out of the measured regions there.
- **`frame_clipping` is judged per component, not on the mask as a whole.**
  Two 5-px-wide background slivers at the frame edge declared the eleven
  interior beans "cut off" (`in_bounds: false`). Clipping is a claim about the
  specimen, so it now requires an edge-touching component comparable to the
  largest (the `analyze_mask` major rule, ≥ 0.25×); a plant that is itself
  mostly out of frame still warns, because its visible sliver IS the largest
  object.
- `correct_color()` returns `(corrected image, card region)` instead of the
  image alone — the card's location is the by-product that makes exclusion
  possible.

### Verified on the real photos (no change needed)

- The scale tool is exact: booth chips ground-truthed at 121–127 px measured
  127 and 124; two CameraTrax chips agreed within 0.5%; a crop that clipped a
  chip fired `marker_touches_crop_edge` (guarding the 2.4% scale error it
  caused), and the wrong polarity fired it both times it was tried.
- Chip calibration (14.85 px/mm) through a 1×1 `rect_grid` cell returned a
  20.7×10.6 mm kidney bean — the full end-to-end mm chain.
- A half-occluded card refuses loudly, quoting PlantCV's inner reason, and
  per-image in a batch; a CameraTrax (non-X-Rite) card corrects fine.

### Tests

Six new or updated, each watched red first — five on the pre-fix code, one
(`test_correction_reports_where_the_card_is`) against the old single-return
API. 310 tests.

## [1.5.5] — 2026-08-30

Findings from an independent panel audit of 1.5.4 (big-pickle and or-deepseek
in full with a rebuttal round; codex timed out mid-run but its narration carried
three reproduced counterexamples), each reproduced against the code before it
was fixed, plus one crash class found while reproducing them.

### Fixed

- **A grid demoted `noisy_segmentation` unconditionally.** 1.5.2 let any grid
  turn the block into an advisory on the premise that the per-cell floor guards
  each cell; it guards near-empty cells only. The calibrated noisy scene (a
  90-px plant and 60 specks) is refused with no grid, but under `nrows=1,
ncols=2` came back as two measured plants of 1,620 and 2,592 px — clusters
  of specks — with `measured: 1, needs_review: 0`. A grid now explains a
  many-component mask only when it has about as many objects as cells (at
  most `NOISE_EXPLAINED_PER_CELL = 4` per cell); the late-germination plate
  (100 objects, 100 wells) still measures, and the refusal says which grid did
  not explain how many components.
- **A dense valid tray was refused for whole-frame coverage.** Two discs
  filling their 1×2 `rect_grid` cells are 72% of the frame, and the
  `implausible_coverage` block ran before the grid. With two or more cells it
  is now an advisory: an inverted mask is caught per cell (the background is
  one object spanning every cell), which needed the next two fixes to hold.
- **A cell measured a fragment of its neighbour's object.** Under that
  inverted tray PlantCV handed cell 1 the whole 400×200 background (caught as
  exceeding) and cell 0 a 544-px OUTLINE of the same object, 195×195 — inside
  the 1.25× ratio, above the floor, measured as a plant with `area=544`. A
  cell whose own object is under `OWNED_MATERIAL_FRACTION = 0.2` of the mask
  material inside it is refused as `object_claimed_by_neighbour`, naming the
  region that owns the rest. Calibrated on the real trays: the clean
  arabidopsis tray owns ≥ 0.999 of every cell; the misaligned X-Rite tray's
  intruded-upon cells own 0.35–0.39 and their own object is their plant
  (kept); the fragment owned 0.049.
- **An image with no measured row counted as measured.** One ellipse spanning
  both cells of a 1×2 grid: both rows `object_exceeds_region`, yet the entry
  was `measured=true` and the summary said `measured 1, needs_review 0`. It is
  now refused as `no_region_measured — 0 of N cells measured: …` with the
  per-cell reasons, and lands on `review_paths`.
- **`auto_grid` leaked sklearn and OpenCV errors.** It fits one mixture
  component per row and per column: one object under any grid raised
  `ValueError: Found array with 1 sample(s) … GaussianMixture` (the batch quoted
  it as the reason), and objects that do not spread into the rows asked (four
  discs in one row, 2×2 grid) gave NaN centres and `cv2.error` from
  `drawing.cpp`. Both are now `RegionSpecError: auto_grid could not infer a
RxC layout from the N object(s) …`, pointing at `rect_grid` or `measure()`.
- **Grid arguments without `nrows`/`ncols` were silently ignored.**
  `mode="rect_grid"`, `mode="bogus"`, `radius=-5` and full rectangle geometry
  each ran a whole-frame measurement with no error, because the recipe
  validator only looked at grid arguments once a grid was given. They are now
  refused before any image runs.
- **Batch duplicates were judged by the spelling.** `./a.png`, a symlink and
  the absolute path were three measurements of one image; the key is now the
  real path, and the summary still lists what was dropped as it was written.
- **The morphology inverted-mask refusal names its one legitimate case.** A
  macro shot of one leaf can genuinely fill the frame (the reason `measure()`
  only warns); morphology keeps refusing — the background's skeleton costs
  80 s and is never a plant — and now says to crop the photo.

### Rejected with evidence

- `vx == 0.0` in `_stem_line_leaves_int32` should be a tolerance (or-deepseek):
  a near-zero `vx` falls through to the int32 overflow check and returns True
  there; the proposed tolerance would only widen the swallow.

### Tests

- 15 new tests, each seen failing first — the owned-material guard by disabling
  `OWNED_MATERIAL_FRACTION` — with positive controls inside the same test
  (the late-germination tray, the dense tray upright, the X-Rite cells). 302
  tests.

## [1.5.4] — 2026-08-29

A remedy-convergence sweep over the leafy real photos (4 photos × 4 refine
chains × 4 prune sizes, after 1.5.3 made each call cheap), plus mutation round 7
over the 1.5.3 guards.

### Fixed

- **A third crash inside `segment_insertion_angle` is named.** PlantCV keeps one
  list of "pruned away" flags and another of computed angles; when an insertion
  segment vanishes for a reason it did not flag, the two desync and it pops an
  empty list — `IndexError` at its line 140 on a real 37-leaf photo. Only an
  `IndexError` raised inside that PlantCV module is turned into
  `insertion_angle_undefined` (the traceback is checked); the rest of the table
  is kept. An `IndexError` from anywhere else still raises.
- **The refusal remedies say what was measured, not what sounded right.** The
  "stem cannot be joined" remedy shipped in 1.5.3 suggested `closing` /
  `fill_holes`; on the real sorghum photo `closing` 7 and 15 both left the stem
  unjoinable — the break came from the refine chain (`opening 5` +
  `median_blur 11`), and a different chain measured the plant. Both that remedy
  and the "too many tips" one now name the chains that worked on the real
  photos (`median_blur 11`; `opening 9` + `median_blur 21`; `prune_size 100`
  warning-free on all three) and that `median_blur 5` was not enough.

### Tests

- Mutation round 7 (`docs/MUTATION-CHECKS.md`): nine 1.5.3 guards; three were
  removable — the palette reset on entering `isolated_pcv_outputs`, the restore
  of the host's palette on exit, and the refit that verifies a `cv2.error` is
  the vertical-stem case — and are now pinned.
- 287 tests.

## [1.5.3] — 2026-08-29

First run of `measure_morphology` on real photographs (eight of the tutorial
images, after `refine(keep_largest)`), plus a mutation round over every guard
shipped since 1.3.1. Each finding was reproduced on synthetic geometry before
being fixed, and re-checked on the photos afterwards.

### Fixed

- **Two raw tracebacks from inside PlantCV no longer reach the caller.** On a
  233-px seedling `measure_morphology` crashed with `IndexError` at some prune
  sizes and `cv2.error: Can't parse 'pt1'` at others. The first: PlantCV's
  `segment_*` functions share one process-global colour palette, and the
  prune-sensitivity pass (`segment_skeleton` at 2× `prune_size`) left a palette
  sized to _its_ segment count — one colour for two leaves. The palette is now
  owned by `isolated_pcv_outputs` (reset on entry, restored on exit) and reset
  again after the sensitivity pass. The second: `segment_insertion_angle` fits a
  line to the stem and draws it across the frame; a vertical stem extrapolates to
  y ≈ −4×10⁹ and OpenCV 4.11 rejects the point. The cause is verified by refitting
  the stem before anything is swallowed; insertion angles are then `null` with
  `insertion_angle_undefined`, and every other trait is kept.
- **Morphology on a big photo took minutes.** PlantCV's per-segment functions
  allocate a full-frame image per segment and prune iterates full-frame
  subtractions: on a 16 MP maize photo whose plant filled 5% of the frame,
  `segment_tangent_angle` alone took 354 s for 14 leaves (710 s per call under
  the profiler). Every morphology trait is invariant to where the plant sits, so
  the skeleton work now runs on the mask's bounding box plus a margin wider than
  any prune, tangent or stem-joining window; the overlay is assembled back into
  the frame. Traits are identical to the uncropped result (tested), the mask
  bounding boxes on the real photos are 6–75× smaller than their frames.
- **An inverted mask is refused before the skeleton is built.** A 94%-coverage
  mask (beans, thresholded the wrong way) was skeletonised for 80 s and then
  refused for "too many tips". `measure_morphology` now refuses
  `implausible_coverage` by name in under a second; `measure()` keeps warning
  only, because a macro shot of one leaf legitimately fills a frame and a
  skeleton of the background has no such case.
- **"Unable to combine stem objects" gets its own remedy.** That PlantCV error is
  a stem in pieces the skeleton cannot join (a gap in the mask, or several
  plants), and it arrived wrapped in the too-many-tips advice to raise
  `prune_size`. It now names the bridge (`closing`, `fill_holes`) or
  `measure_regions()`.

### Tests

- Mutation round 6 (`docs/MUTATION-CHECKS.md`): seventeen guards from 1.3.1–1.5.2
  disabled one at a time; two were removable with a green suite and are now
  pinned — the noise rule's largest-fraction clause, and the per-cell
  `multi_specimen` whole-object judgment, whose existing leaf re-entry test had a
  fixture PlantCV assigned to the other cell, so it could not fail.
- Five new morphology tests (palette starvation, vertical stem, inverted mask
  before skeletonise, unjoinable stem remedy, crop equivalence on a 2000×2400
  frame). 283 tests.

## [1.5.2] — 2026-08-29

Findings from an independent two-model panel audit of 1.5.1 (or-grok,
or-deepseek; codex was quota-refused), each reproduced against the code before
it was fixed.

### Fixed

- **A plant filling its cell was called an inverted mask.** `measure_regions`
  ran the whole-frame `implausible_coverage` check (50% threshold, RGB polarity
  remedy) on each cell's own pixels, so two discs filling tight `rect_grid`
  cells came back "72% of the frame … probably INVERTED … opposite
  object_type" on every region. Real trays hid it because `auto_grid` cells
  are ~15% filled. The per-cell coverage check is gone (the whole-frame check
  already ran at segmentation); what a cell CAN hide is several plants, so it
  now carries `multi_specimen` when its labelled object is several
  comparably-sized components — judged on the whole object, not the cell
  crop, because a leaf that loops out of the cell and back is two pieces in
  the crop and one plant in fact.
- **A late-germination plate was withheld before its grid could run.**
  `measure_images` applied `noisy_segmentation` (blocking) to the whole mask
  before partitioning; a 96-well plate with ten germinated wells and 86 late
  ones is 90 non-major components and was refused with `nrows=10, ncols=10`
  given. With a grid the code is now an advisory on the row; the per-cell
  degeneracy floor guards each well.
- **Batch grid rows the guard had already called a merge were returned
  measured.** `object_exceeds_region` rows in `measure_images` are now
  `measured=false` with the reason (interactive `measure_regions` keeps the
  number beside the numbered overlay). On the real X-Rite tray this withholds
  the 8 merged cells.
- **A small thermal plant erased by `fill_size` was blamed on the band.**
  `segment_thermal` raised the degenerate refusal before building
  `fill_erased_mask`, so a 150-px plant under the default `fill_size=200` was
  told to widen the band (which then selects background). The refusal now
  carries the fill_size sentence.
- **Batch recipe validation** now covers `mode`, `radius`, the 400-region
  cap, and requires BOTH `nrows` and `ncols` — `nrows=4` alone silently
  measured 4×1 row strips as plants.
- `suggest_segmentation` warns (`empty_mask`) when the recommended polarity
  selected nothing (a blank frame recommended 'dark' at 0.0% as unambiguous).
- `refine_dropped_object` says what it knows — "the last op that raised the
  component count" — instead of attributing every drop to that op; its
  closing sentence no longer claims every dropped object is a leaf (objects
  under 10% of the largest are not reported).
- `noisy_segmentation` is worded per modality (a thermal frame is told about
  its band, not the colourspace sheet).
- A cell refused as claimed-by-neighbour reports the `region_coverage` its
  reason describes instead of 0.0.
- An explicit `analyses=[]` is refused ("No analyses requested") at every
  tool instead of silently measuring size; the check runs before any grid is
  built.

### Tests

Guards that were removable with a green suite are now pinned:
`region_count_mismatch`, `marker_fills_crop`, the firing side of
`refine_large_change`, a not-noisy tray-shaped mask staying measurable, a
1.10× overhang not tripping `object_exceeds_region` (and 1.40× tripping it),
`mode`/`radius`/half-geometry recipe errors, `indices` on an RGB
`measure_regions`, thermal `fill_erased_mask`, the claimed-cell rule in
`grid_misaligned`, and a leaf re-entering its cell staying one plant.

## [1.5.1] — 2026-08-29

Documentation only; no code change. Released so the PyPI project page carries
the current README (PyPI captures it at upload).

### Changed

- **README is a front door** (172 lines): the two-image argument, install,
  configure, the tools table, one `segment()` response, what it refuses and
  why, security, licensing. Measured against nine popular MCP server READMEs,
  the previous page had the most top-level sections of the set (21) and the
  latest install section.
- **`docs/GUIDE.md`** carries everything else, in workflow order: each tool's
  parameters and guards, the measured facts behind them, a reference of all
  25 warning codes with which ones block the batch, worker isolation, read
  roots, the security boundary. Two new overlays (numbered tray regions,
  numbered morphology skeleton) rendered from the fixture; the original two
  regenerated with the cyan outline.
- The security section no longer claims read roots are unimplemented (they
  shipped in 0.9.0).

## [1.5.0] — 2026-08-29

Findings from the first run of the unattended batch path on real photographs
(12 tutorial images: trays, colour cards, side views).

### Added

- **`measure_images` measures per plant when given a grid.** Five of the nine
  images a real batch "measured" were trays, returned as one group area
  (`area=441,080` for 28 arabidopsis plants) with only a `multi_specimen`
  advisory. `nrows`/`ncols` (plus `rect_grid` geometry) now route each image
  through the same partition `measure_regions()` uses; the row carries
  `regions` and `regions_measured` instead of `traits`, and the group
  advisory is dropped because there is no group number.
- **Time budget and timing.** Real photographs took 9–11 s each under load,
  so the 200-image cap alone allowed a ~30-minute call with no output.
  `max_seconds` (default 300) bounds the call: images not started in time
  are returned as `not_run` with `summary.not_run_paths` for resubmission;
  every row reports `seconds` and the batch `elapsed_s`.
- **`noisy_segmentation` guard**, shared by `segment()` (advisory),
  `suggest_segmentation()` and the batch (blocking). A sorghum-in-chamber
  photo was measured as one 650,000-px plant at 118 components (522 at
  `fill_size=50`). Calibrated on the real set: ≥50 components that are not
  major objects and no object holding half the mask — which keeps a
  27-seedling tray (22 minor components) and the arabidopsis trays (14–15)
  measurable while withholding the sorghum (116 / 520).
- **Batch summary triage fields**: `unique`, `duplicates_dropped` (the same
  path twice is measured once), `with_advisories`, `advisory_counts`.

### Changed

- **A recipe error is raised once, before any image runs.** `channel="zz"`
  used to run the whole loop and return N identical `UnknownChannelError`
  rows; channel, method, object_type, analyses, `max_seconds` and grid
  geometry are validated up front.

## [1.4.0] — 2026-08-29

Findings from the first dogfood on REAL hyperspectral and thermal data
(Danforth Center tutorial cubes and a FLIR tray frame) after every earlier
round had used PlantCV's 43×31 test cube and synthetic frames.

### Added

- **`measure_regions()` works on thermal and hyperspectral sessions.** A
  FLIR frame of a 20-plant tray could only be measured as one mask, while
  its `multi_specimen` advisory sent the caller to a tool that refused the
  session. The per-region partition (grid, PlantCV labels, empty /
  claimed-by-neighbour / too-small refusals, `object_exceeds_region`) is now
  shared by every modality; thermal sessions return per-region temperature
  statistics through `analyze.thermal`, hyperspectral sessions per-region
  index statistics through `analyze.spectral_index` (`indices`, default the
  session's index, with the pinned white/dark calibration). Arguments that
  belong to another modality (`analyses`, `px_per_mm`, `include_histograms`
  on a typed session; `indices` on an RGB one) are refused by name, not
  ignored.
- **`threshold_outside_range` advisory.** On a real leaf cube (NDVI
  0.19–0.89) the default `threshold=0.2` sat below the minimum and selected
  every pixel; 0.95 sat above the maximum and selected none, and neither
  result blamed the threshold. `segment_hyperspectral()` now says which side
  of the index range the threshold falls on; `segment_thermal()` says when a
  band encloses the whole frame, and refuses outright a band that lies
  entirely outside it, naming the frame range.
- **Band-less `segment_thermal()` refuses with the frame's range and
  percentiles** (p5–p95) instead of "give min_c and/or max_c" alone, so the
  first call is no longer a blind guess.

### Changed

- **Refusals and advisories name the right knob for the modality.** Only
  the inverted-mask remedy had ever been written for thermal; `empty_mask`,
  degenerate-mask refusals from `measure_spectral()` / `measure_thermal()` /
  `segment_thermal()`, and `implausible_coverage` on cubes all said "re-run
  segment() with a different channel or method". A per-modality `Remedies`
  bundle now supplies the sentence for RGB, hyperspectral and thermal.

## [1.3.1] — 2026-08-28

The two LOW findings left open from the real-photo dogfood.

### Added

- **`refine()` says when an op throws away a leaf.** On a sorghum photo
  `opening` split a leaf off the plant and `keep_largest` discarded it; the
  17% change sat under the `refine_large_change` alarm and only the overlay
  showed it. The refinement is now traced op by op: any component ≥10% of the
  largest component present before an op that the op removes entirely is
  reported as `refine_dropped_object`, naming the op, the object's size, and
  the earlier op that split it off (the largest three are listed, the rest
  counted). `keep_largest`, `fill`, and an `erode` that eats a leaf all trip
  it; specks do not.
- **`suggest_segmentation` says when its recommendation is noise.** The
  polarity report's `ambiguous` flag only compares the two polarities'
  coverage, so on sorghum-in-a-chamber `a`/otsu recommended 'dark' — 118
  components of chamber-wall texture at 12.9% — with `ambiguous: false`. Each
  polarity now reports `largest_fraction` (largest component / masked pixels),
  and `polarity.warnings` carries `noisy_segmentation` when the recommended
  polarity has ≥20 components with the largest under half the mask, pointing
  at the colourspace sheet and at `refine()`.

## [1.3.0] — 2026-08-28

Findings from the first dogfood on REAL photographs (PlantCV tutorial images:
trays, colour cards, side views, seeds) after three rounds on synthetic
renders had run dry.

### Added

- **`measure_regions` says when a cell's object is not inside the cell.**
  PlantCV's `create_labels(roi_type="partial")` hands any object overlapping a
  cell to that cell WHOLE, and reports the cell it also overlapped as empty. On
  an X-Rite tray photo a misaligned `auto_grid` therefore returned objects
  620–785 px wide inside 369-px cells — two plants per row — with
  `regions_measured: 17` and no warning. Each region now carries
  `object_exceeds_region` when its object's bounding box is ≥1.25× the cell
  (measured: leaf-tip overhang on a tight clean-tray grid reaches 1.02×, merged
  neighbours 1.68–2.13×), and a cell whose material was assigned to a neighbour
  is reported as `object_claimed_by_neighbour` naming that region instead of
  "no plant material". Under `auto_grid`, both together raise a set-level
  `grid_misaligned` advisory pointing at `rect_grid`.
- **Overlays outline the mask in cyan** on its own boundary pixels (thickness
  scaled to the frame so it survives the client downscale), in addition to the
  red tint. A red tint on a red subject (beans, red colour-card
  chips) was invisible, so "look at the overlay" could not show what was
  selected. Unmasked pixels are still never touched.

### Changed

- **Morphology refusal stops recommending `prune_size` when it cannot help.**
  On a real sorghum photo the refusal said "raise prune_size" at 15, 30, 100
  and 200 while the segment count sat at 126; only `refine()` got the plant
  analysed. When doubling `prune_size` keeps ≥80% of the segments the message
  now says raising it does not help and points only at `refine()`.

## [1.2.1] — 2026-08-28

Second live dogfood, against the released 1.2.0 server: all six 1.2.0 fixes
verified over the wire; one new defect.

### Fixed

- **Non-colour images are refused by name at the load boundary.** A 1-channel
  PNG used to fail three different ways — a raw OpenCV `cvtColor … 'scn' is 1`
  traceback from `segment()` and from the batch's `refused_because`, and
  PlantCV's bare `Input image is not RGB!` from `suggest_segmentation()`.
  `imaging.decode_image` now raises `NotColorImageError` naming the file, its
  channel count, and `segment_thermal()` as the likely intent, so every RGB
  tool refuses the same way. An undecodable file's `Failed to open` message now
  says it is not a decodable image and points cubes and thermal files to their
  own segmenters.

## [1.2.0] — 2026-08-28

Findings from dogfooding the released server end-to-end over a live MCP
connection (all three modalities, real fixtures) — led by one critical defect
no code review had caught, because only a real client could see it.

### Fixed

- **Refusal messages reach the client again on mcp ≥ 2.1.** mcp 2.1 masks any
  exception that is not a `ToolError` to a bare `Error executing tool <name>` —
  the right contract for a network service, and exactly the wrong one for a
  local instrument whose refusal messages are the product. Verified live: the
  "this is a thermal session, use measure_thermal()" guidance reached the
  client as nothing at all, and so did every other guard. Every tool now
  converts exceptions to `ToolError` at the boundary, keeping the class name;
  the lockfile moves to mcp 2.1.1 so the tests exercise the real masking
  semantics.
- **Read roots travel with every worker request.** They were snapshotted at
  worker spawn, so a warm worker kept enforcing a policy the parent had since
  changed. Roots are request state, not process state.
- **The morphology overlay now carries PlantCV's segment id digits.** The docs
  promised "the number drawn on the picture"; the labeled image PlantCV draws
  the digits on was being discarded in favour of its unlabeled twin.
- **The thermal `implausible_coverage` advisory gives thermal advice.** It told
  users to flip `object_type`, a parameter `segment_thermal()` does not have;
  it now says to narrow the temperature band.

### Added

- **Tiny frames are upscaled so their overlays can be looked at.** A 31×43
  hyperspectral cube's overlay was an unreadable 1:1 thumbnail — for a product
  whose core discipline is "look at the overlay". Frames under 256 px on their
  longest edge are upscaled by an integer factor (nearest neighbour, crisp
  pixels), and `overlay_scale` reports it, as ever.
- **`list_methods()` reports `server_version`.** The engine version alone could
  not say which plantcv-mcp answered; a stale cached server was
  indistinguishable from current over the tool surface (found live: a 1.0.0
  uvx cache).
- **`implausible_longest_path` advisory.** PlantCV can report a longest_path of
  7 px for a 343 px tall object on a fragmented mask (observed live on the
  regions path) — an artefact that reads exactly like a measurement. Both
  measure() and measure_regions() now flag a longest_path shorter than a tenth
  of the bounding box's long side.

## [1.1.0] — 2026-08-28

Every confirmed finding from the second multi-judge panel audit (of 1.0.1,
2026-08-27): eight defects and four hardening items, each re-verified against
source before acceptance; ~10 other findings were rejected with evidence.

### Security

- **Read-root containment now lives at the read boundary itself.**
  `read_image_bytes()` — the one place bytes leave the disk — resolves and
  checks every path, and opens the resolved path it checked. Previously the
  check ran only at the tool layer, and the ENVI loader's derived sibling
  (`.hdr` ↔ `.raw`) was never checked at all: a symlinked `.raw` beside an
  in-root `.hdr` read bytes from outside the configured roots. The
  hyperspectral and thermal tool paths also discarded `check_readable`'s
  resolved path and re-read the original. Both mechanisms are gone.
- **CLI-configured read roots (`--root`) now reach the analysis worker.**
  `spawn` re-imports modules, so roots set via `set_roots()` did not exist in
  the worker process; the parent now passes its effective roots at worker
  start.

### Fixed

- **Calibration references are digest-pinned.** White/dark reference files are
  hashed at `segment_hyperspectral()` time and verified at `measure_spectral()`
  time; a reference that changed in between is refused
  (`CalibrationReferencesChangedError`) instead of silently changing every
  calibrated number. Reference files are also loaded in the server process now,
  never inside the worker.
- **A rotated marker no longer overstates the scale.** Marker length comes from
  the minimum-area rotated rectangle, not the axis-aligned bounding box: a
  square marker photographed at 45° previously calibrated `px_per_mm` ~41%
  high, and `marker_not_round` could not catch it (a rotated square's bbox is
  square). The roundness check now uses the rotated rect's own sides.
- **A calibration crop that hangs over the frame edge is refused.** It was
  silently clamped to fit; a marker cut by the clamped edge produced a
  plausible but wrong scale, and the edge-contact warning then blamed polarity.
- **Regions are held to the same degeneracy floor as whole-frame measure().**
  A few stray pixels in a grid cell previously came back as a full trait row
  indistinguishable from a real seedling; such cells are now refused by name
  (`measured=false` with the reason).
- **A non-finite `px_per_mm` is refused on every path.** The check moved into
  `convert_units()` itself; `measure_regions()` previously let `NaN` through
  (`NaN <= 0` is false) and returned NaN traits labelled `mm`.
- **A thermal `.npz` holding several arrays is refused naming them.** The
  loader silently used whichever array numpy listed first.

### Added

- **`nan_pixels` advisory and per-index `finite_pixel_count` on
  `measure_spectral()`.** min/max already skipped non-finite index values
  silently while `pixel_count` claimed the whole mask; the dropped evidence is
  now counted and named.
- **`warnings` on `measure()` results.** Mask-level advisories
  (`frame_clipping`, `multi_specimen`, `implausible_coverage`) are re-derived
  at measure time by the same code segment() uses, so the trait table — the
  artifact people keep — carries its own caveats.
- **Sessions require a digest, and hand out read-only masks.** The digest
  default (`""`) silently disabled the stale-image guard for any future caller
  that forgot it; the guards are now unconditional. The stored mask refuses
  in-place writes rather than trusting every future call site.
- **A worker that survives SIGKILL is reported, not ignored.** After the
  kill-and-join, a still-alive worker (uninterruptible kernel sleep) raises
  naming the pid instead of silently stacking a fresh worker on the zombie.

## [1.0.1] — 2026-08-27

The four findings confirmed by the 2026-08-27 multi-judge panel audit of 1.0.0
(every finding re-verified against source before acceptance; 12+ others were
rejected with evidence).

### Fixed

- **An unpicklable exception no longer kills the worker and loses the original
  error.** `_serve`'s error-send was outside any `try`: an exception whose
  pickle fails crashed the worker, and the parent reported a generic
  `WorkerCrashedError` instead of the real error. The err-send now falls back
  to a `RuntimeError` carrying the original exception's type and text, and the
  worker survives the call.
- **`refine(fill, size=0)` is refused.** PlantCV's `fill` no-ops on `size=0`,
  so the op would have been recorded in the session's lineage as if it had run
  — exactly the silent no-op this module's validation exists to prevent.
  `size` now requires `>= 1`.
- **The calibration-degenerate refusal names non-finite references.** A NaN in
  a white/dark reference correctly refused calibration, but the message said
  the span was "not positive"; it now says the reference contains invalid
  (NaN/Inf) pixels and where the count lies.

### Added

- **`nan_pixels` advisory on `segment_thermal`.** Non-finite pixels were
  excluded from the temperature band correctly but silently; the segmentation
  now reports how many pixels the band could never select.
- Regression tests pinning behavior the panel questioned: a worker crash
  landing on the `WORKER_MAX_TASKS` recycle boundary, and a proof that the
  calibration span check is exactly PlantCV's own `calibrate()` denominator
  (per column × band mean — a dead column refuses, a dead pixel does not).

## [1.0.0] — 2026-08-27

Sub-project E — the last of the post-0.5.0 roadmap
(`docs/superpowers/specs/2026-08-27-backlog-integration-plan-of-attack.md`): the
tool surface this server set out to cover is complete, hence 1.0. Design:
`docs/superpowers/specs/2026-08-27-hyperspectral-thermal-design.md`.

### Added

- **Typed sessions.** `Session.kind ∈ {rgb, hsi, thermal}`; every measurer
  refuses the wrong kind naming the right tool.
- **`segment_hyperspectral` / `measure_spectral`.** ENVI cubes (`.raw` + `.hdr`;
  either path accepted — PlantCV derives the header by stripping the raw file's
  extension, and handed the `.hdr` itself it reads the header as pixels) segment
  by any of PlantCV's 31 spectral indices and measure index statistics, with the
  full per-band spectrum opt-in. Guards, all measured on 4.11.3:
  - **An index computed on integer counts wraps around** (uint16 NDVI read 65.3
    on a [-1, 1] index). Cubes are calibrated to reflectance from white + dark
    references, or cast to float with `uncalibrated_cube` (indices are relative).
  - **A degenerate reference pair is refused** (`white − dark` not positive
    everywhere): PlantCV's own `calibrate()` silently clips that case to 1.0.
  - An index the wavelength range cannot support is refused by name.
  - Both ENVI files are hashed into the session digest (a changed header refuses
    at measure time exactly like a changed image).
- **`segment_thermal` / `measure_thermal`.** FLIR radiometric `.jpg` (flyr),
  `.csv`, and `.npz` frames segment by a °C band and measure max/min/mean/median
  temperature; a band selecting nothing is refused; masks are never borrowed
  from RGB sessions.
- **Real-data evals** on PlantCV's own MPL-2.0 test data, vendored with a NOTICE
  (`tests/fixtures/plantcv/`): the corn-kernel cube (31×43 px, 580 bands)
  segments and measures with thresholds taken from its measured NDVI
  distribution; `measure_thermal` reproduces PlantCV's own mean (33.509482) on
  its 480×640 frame + mask to 1e-6; a real FLIR JPEG (19–24 °C) segments by
  temperature. Synthetic known-value evals: a cube whose NDVI is 0.6/−0.2 by
  construction (recovered to ±0.01, calibrated and uncalibrated), a °C frame
  with a known warm disc.
- Both new analyses run in the isolation worker like every other analysis.

## [0.9.0] — 2026-08-27

Sub-project D of the roadmap. Design: `docs/superpowers/specs/2026-08-27-read-roots-design.md`.

### Added

- **Read-root allow-list.** `plantcv-mcp --root DIR` (repeatable) or
  `PLANTCV_MCP_ROOTS` (`os.pathsep`-separated) confines every path argument —
  `segment`, `suggest_segmentation`, `calibrate_scale_from_marker`, and every
  entry of `measure_images` — to the named directories. Paths are resolved with
  `os.path.realpath` **before** the containment check, so `..` and symlinks are
  followed first: a symlink inside a root that points outside is refused. A batch
  with one stray path is refused whole, before any file is read. Unset, behaviour
  is unchanged (the documented local trust boundary). `list_methods()` reports
  the policy as `read_roots`; `SECURITY.md` names the scope.

## [0.8.0] — 2026-08-27

Sub-project C of the roadmap. Design: `docs/superpowers/specs/2026-08-27-isolation-design.md`.

### Added

- **Every PlantCV analysis runs in a worker subprocess, by default.** `measure`,
  `measure_regions`, `measure_morphology`, `measure_images` and `refine` dispatch
  through `workers.dispatch()` to one warm `spawn`-context worker (never `fork`:
  the server runs anyio worker threads). A native crash inside PlantCV/OpenCV —
  the class 0.5.0 closed one instance of by validating geometry — is now a
  `WorkerCrashedError`/tool error naming the signal, and the next call starts a
  fresh worker; the server never executes native analysis code. Exceptions raised
  inside the worker come back as the same type, so a `MorphologyRefusedError` still
  reads as one at the tool layer. The worker is recycled after 200 calls.
- **Default on, on evidence.** The plan's gate was "opt-in if > 25 % overhead on
  the 3000×3000 fixture"; measured: in-process 1841 ms, isolated 1983 ms, **+7.7 %**.
  `plantcv-mcp --no-isolate` or `PLANTCV_MCP_ISOLATE=0` runs analyses in-process;
  the console script now parses arguments (`--isolate/--no-isolate`).
- `analysis.py` — the five analysis entry points with picklable arguments and
  results, used identically by both modes; `RegionSet`'s PlantCV ROI objects stay
  on the worker side, only bboxes cross.
- Tests: an `os.abort()` in the worker is a tool error the server survives (and
  a mutation that swallows the crash fails both tests); isolated and in-process
  results are equal for `measure`/`measure_regions`/`measure_morphology`;
  refusals keep their type; two threads through one worker each get their own
  numbers; the fresh-process tool-layer driver passes with isolation on.

### Changed

- "Drop `pcv.outputs` reliance" from the audit backlog is closed by isolation
  rather than removal: 15 of PlantCV's 19 morphology functions report only
  through `pcv.outputs`, so it cannot be dropped — but a worker's globals are
  nobody else's. The in-process lock stays for `--no-isolate`.

## [0.7.0] — 2026-08-27

Sub-project B of the roadmap. Design: `docs/superpowers/specs/2026-08-27-morphology-design.md`.

### Added

- **`measure_morphology(session_id, prune_size=15, tangent_size=25, px_per_mm)` —
  skeleton-based traits for one plant**, returning PlantCV's per-segment table
  (path/euclidean length, curvature, angle, tangent and insertion angle), per-plant
  stem height/length/angle, tip and branch-point counts, cycles and segment widths,
  together with the **numbered-segment overlay**: a segment `id` is the number on
  the picture. Runs entirely under `PCV_OUTPUTS_LOCK` — 15 of PlantCV's 19
  morphology functions report only through `pcv.outputs`.
  Every guard below was measured on PlantCV 4.11.3 against a synthetic plant of
  known geometry (stem + three leaves at 30/45/60°, lengths 90/80/70 px):
  - **A vertical stem yields `stem_angle = -14373°`** (PlantCV's slope-based
    estimate blows up). Returned as `null` with `stem_angle_undefined` instead of
    as a number.
  - **`tangent_size` default 25 is measured, not guessed.** Insertion-angle bias
    fell from 24.5° (10 px) to 5.9° (25) to 4.2° (30); PlantCV fits `size` pixels
    from each end, so `2 × size` longer than a leaf collapses its angle to `0.0`
    (`segment_tangent_angle.py:102`). `tangent_window_exceeds_segment` flags it.
  - **`prune_size_sensitive`** when the segment count changes by >30% at twice
    the prune size — then the table describes the parameter, not the plant.
  - **PlantCV's own abort on a fragmented skeleton** ("Too many tips found per
    segment, try pruning again") arrives as a refusal carrying the segment counts
    at `prune_size` and `2×prune_size`, not as a stack trace.
  - PlantCV's `segment_id` reuses a process-global cached colour palette
    (`params.saved_color_scale`) and indexes past it when a later plant has more
    segments; the cache is reset inside the lock.
  - Leaf-less skeletons (a bare stem, a ring) are reported with an empty table and
    `no_leaf_segments`, so cycles/tips/stem can still say why. Multi-plant masks
    are refused naming `measure_regions()` and `refine(keep_largest)`.
  - Known-geometry eval: leaves recovered in order, insertion angles within 12°,
    lengths within 15%; `stem_height` is PlantCV's base→topmost-junction height.
  - `'NA'` strings PlantCV emits for undefined traits become `null`.

## [0.6.0] — 2026-08-27

First step of the post-0.5.0 roadmap
(`docs/superpowers/specs/2026-08-27-backlog-integration-plan-of-attack.md`).

### Added

- **`refine(session_id, ops)` — mask refinement as a session→session operation.**
  Applies an ordered list of morphological ops (`fill_holes`, `fill`, `erode`,
  `dilate`, `opening`, `closing`, `median_blur`, and our own `keep_largest`) to a
  session's mask and mints a NEW session, returning the refined overlay plus
  before/after diagnostics and warnings — never traits. The original session is
  untouched, so a refinement that looks wrong is discarded rather than undone.
  - **Validation is all-or-nothing and stricter than PlantCV's.** PlantCV silently
    no-ops on `fill(size=-1)`, `erode(i=0)` and an even `median_blur` kernel
    (measured); a no-op recorded in the lineage as if it had run would be a lie,
    so every op is checked — name, required params, ranges, unknown params —
    before the first one touches the mask, and the error names the op index.
  - **A refinement that leaves no measurable plant is refused, not minted**, with
    before/after `mask_fraction`, `component_count` and `largest_area`.
  - `refine_large_change` advisory when the mask changed by more than 25%.
  - Known-value eval: a disc with a hole and salt noise measures wrong first
    (positive control), then `[fill_holes, keep_largest(1)]` recovers the area
    within 1%.
- **`lineage` on every trait table.** `measure()` and `measure_regions()` results
  carry the ops that produced their mask (`[]` for an unrefined session), so two
  tables made differently can be told apart. `Session` gains `lineage` and
  `parent_id`.
- `list_methods()` publishes `refine_ops` with each op's parameter constraints;
  the test suite applies every published op with its example so a documented op
  can never be a dead one.

## [0.5.0] — 2026-08-27

Findings of an adversarial audit run against 0.4.1 (Codex consult, every item
reproduced before it was fixed). Three were correctness defects in the shipped
runtime, not backlog.

### Fixed

- **Concurrent measurements corrupted each other through `pcv.outputs`.** The
  server's safety argument — synchronous tools run inline on the event loop, so
  two analyses can never interleave — was true for mcp 1.28.1 and became false
  when the dependency floor moved to `mcp>=2`: mcp 2.x runs synchronous tools on
  worker threads (`func_metadata.py`: `anyio.to_thread.run_sync`) and dispatches
  requests concurrently. Reproduced with two sessions and a widened window: one
  thread's `pcv.outputs.clear()` erased the other's observations (`Expected
observation group 'default_1' not found`), and one call returned the OTHER
  session's area as its own. One process-wide lock (`measurement.PCV_OUTPUTS_LOCK`,
  via `isolated_pcv_outputs`) now guards the snapshot → clear → analyze → read →
  restore section in both `measure()` and `measure_regions()`; the regression test
  drives a cross-path pair on two threads and fails without it.
- **Malformed `rect_grid` geometry crashed the whole server.** `coord=[-10, -10]`
  with a 50×50 cell on a 100×100 image passed `build_regions` and reached native
  OpenCV/PlantCV inside `measure_regions`, which died with SIGSEGV (exit 139) —
  taking every session with it, since this is a stdio server. `build_regions` now
  refuses non-positive `height`/`width`, non-positive `radius`, a missing
  `spacing` (required even for one cell: pinned PlantCV rejects it with a message
  that blames the wrong argument), and any cell that lies partly outside the
  image. An off-image cell previously reported "No plant material" — misleading,
  since the cell was off the frame, not empty.
- **Time-of-check/time-of-use hole in the stale-image guard, in both
  directions.** `segment()` decoded the file, built the mask, and only then hashed
  the path; `measure()` decoded and then hashed separately. A same-shape
  replacement landing in either window bound the OLD mask to the NEW file's hash,
  and the integrity check then passed. Both paths now read the bytes once, hash
  those bytes, and decode those bytes (`imaging.load_image_with_digest`); the
  regression swaps the file mid-segmentation and expects `measure()` to refuse.
- **`SessionStore` was not thread-safe.** `get()` is check-then-act and
  `create()` is insert-then-evict; under mcp 2.x worker threads an interleaving
  raised a bare `KeyError` for a session present a moment earlier. The store now
  carries its own lock (deliberately not the PlantCV analysis lock).
- **`pcv.outputs` restore was incomplete.** `clear()` resets `measurements`,
  `images`, `observations` and `metadata`; only `observations` was restored, so a
  host application using PlantCV directly had three tables silently emptied.

### Changed

- **`measure_images` now takes the whole recipe: `ksize`, `offset` and
  `color_correct`.** The tool tells users to settle a recipe with `segment()` and
  apply it, but could not accept the kernel parameters of the `mean`/`gaussian`
  methods or the colour-correction flag, so it silently ran a different threshold:
  1900 px vs 4536 px on the same file. The returned `recipe` records all three.
  An image that cannot be colour-corrected when asked is refused with the reason
  (`ColorCardNotFoundError`), never measured raw.
- **Every number-bearing result names its engine.** `engine: {name, version}`
  was added to `measure()` in 0.4.0 and is now on `measure_regions` and
  `measure_images` too; a stored trait table from any tool can say what produced
  it.
- **The server identifies its version at initialize.** `MCPServer` defaults
  `version` to `""`, and that empty string is what clients saw in `serverInfo`.
  Now `version=__version__`, checked through a real in-memory client handshake.
- The `plantcv==4.11.3` pin is described as PlantCV-version stability rather
  than determinism: `uvx plantcv-mcp` does not consume this repository's
  `uv.lock`, so the rest of the dependency set may vary within bounds.

### CI

- The sdist "exactly what we intend" step asserts every file in the allow-list
  (`CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff` were not checked).
- The citation workflow also holds `CITATION.cff` `date-released` to the
  CHANGELOG date for the pyproject version; its error message had instructed
  updating both fields while checking one.
- The installed-wheel smoke test now runs the `plantcv-mcp` console script as a
  real stdio subprocess and completes an initialize handshake, instead of only
  importing the package and listing tools in-process.
- `tests/test_concurrency.py` (forced-interleave races), MCP-layer tests for
  `calibrate_scale_from_marker` and invalid geometry (`ToolError`, not a crash),
  and batch-parity tests through `call_tool`.

## [0.4.1] — 2026-08-02

### Added

- **Community-health and repo-hygiene files, matching the standard set by
  `data-aggregator-mcp` and `plant-genomics-mcp`.** An earlier parity audit
  compared this repo only against `ldraw-mcp`, which is itself thin on these, so
  the whole tier went unnoticed: `CONTRIBUTING.md`, `SECURITY.md`, issue forms
  (bug report + feature request + a config pointing security reports at private
  advisories), a pull-request template, `.editorconfig`, `.mcp.json`, `glama.json`,
  a CodeQL workflow, and a Dependabot config.

  **Dependabot uses the `uv` ecosystem, not `pip`.** This is a uv-locked project;
  the pip ecosystem would update `pyproject.toml` and leave `uv.lock` stale, which
  CI installs with `--frozen` and would fail on. Dependabot's native uv support
  reads both together.

  `CONTRIBUTING.md` and `SECURITY.md` were added to the sdist allow-list.
  hatchling's allow-list drops anything unlisted **silently** — verified with
  `tar tzf` on a real build rather than assumed, the same way a `NOTICE` was
  previously found missing.

  `SECURITY.md` documents this server's actual trust boundary and defers to the README's
  "Security and trust boundary" section as authoritative rather than restating it:
  this server reads image files anywhere the running user can read, deliberately and
  without a sandbox. It also states what is **in** scope — a path the caller did not
  ask for, non-image content disclosure, or an escape from the running user's own
  permissions — so "it read the file I asked it to read" is not filed as a
  vulnerability.

- **README gained a Glama badge, and its licence badge is now derived rather than
  hardcoded.** It read `badge/license-MIT-green`, a literal that would keep claiming
  MIT if the licence ever changed; it now reads `pypi/l/plantcv-mcp`. Verified to
  resolve to MIT before switching.

- **`server.json` is validated against the registry's own published schema.**
  `breedsim-mcp` v0.4.0 was tagged, uploaded to PyPI and GitHub-released before
  the MCP registry refused it with a 422: its description had grown past a
  100-character cap that nothing local measured. The publish workflow is the only
  thing that checks registry constraints, and it runs on tag push — after the
  version is already burned. This server's description is **91 characters**: it
  passes today with nine to spare, and nothing here was measuring it.

  Rather than copy the one constant, the check validates the whole document
  against the dated `$schema` `server.json` already declares, which is the
  registry's own statement of what it accepts. That covers the four other length
  caps and the required-field list as well. The schema is vendored at
  `tests/server.schema.json` rather than fetched, keeping the suite offline and
  deterministic, and a test asserts the vendored copy's `$id` still matches the
  declared `$schema` so the pin cannot drift silently.

  Verified by mutation rather than assumed: a 282-character description was
  written into the real `server.json` and the suite watched to fail on it, with a
  non-length failure (a missing required field) and an in-test positive control
  so a validator that raised on everything could not read as a working guard.

## [0.4.0] — 2026-08-01

### Added

- **`measure_regions()` — one row per plant.** `measure()` treats the whole frame
  as a single region, so a tray of seedlings was merged into one object and every
  size trait described the group; `multi_specimen` could warn about it but nothing
  could measure it. Regions come from `mode="auto_grid"` (PlantCV infers the
  layout from the mask; give only rows and columns) or `mode="rect_grid"`
  (explicit geometry). The response carries an overlay with every region outlined
  and numbered, because per-region numbers are unreadable without a picture
  saying which region is which.

  **An empty cell is refused by name, not reported as zero.** Measured on PlantCV
  4.11.3: for a 2×2 grid with one empty cell, `create_labels` returns n=4 and the
  analysis emits a complete trait set with `area = 0.0` for the empty one. That is
  the same failure `assert_not_degenerate` exists to stop in the single-region
  path. `np.unique(labeled)` is the discriminator, and such a region returns
  `measured: false` with a reason.

  That same measurement settled the index mapping: group `default_{i+1}`
  corresponds to region `i`, with **no shifting when a cell is empty**. Had
  empties been dropped, every trait after a gap would have been attributed to the
  neighbouring plant. The tests use plants of deliberately different sizes so a
  one-off shift is detectable at all — a fixture of identical plants could not
  fail that test.

- **Traits are now checked against shapes whose geometry is known in advance.**
  An 80×80 square must measure 6400 px, and it does. Every prior test compared
  this server against its own previous output, which cannot catch a change that
  is consistently wrong. This one can: an external oracle, arithmetic rather than
  a stored baseline.

- **`measure()` reports the engine that produced the numbers.** The result now
  carries `engine` with the PlantCV version. It was previously reachable only
  through `list_methods`, so a saved trait table could not be traced back to the
  version that measured it — and PlantCV's own trait definitions do change
  between versions.

- **A fresh-process test that drives the tool layer and nothing else.** Three
  sequential `call_tool` invocations in a subprocess that has never touched
  PlantCV directly, asserting the 6400 px oracle at the end.

  This exists because of a bug in a SIBLING server, not one found here: in
  breedsim-mcp, rpy2 published its conversion rules into a `ContextVar` at import
  time, the import happened inside the first request, and the rules were
  discarded when that request returned — while 27 tests passed throughout,
  because a test that imports the dependency into pytest's root context masks the
  whole class of failure. Nothing here is known to be broken; what was missing was
  the ability to notice. PlantCV has import-time global state of its own
  (`pcv.params.sample_label`, which this package reads), so a case covers a host
  process that sets it before importing us. The file carries its own positive
  control proving the driver can actually fail.

### Changed

- The `multi_specimen` warning pointed at "roi.auto_grid (phase 2)". Phase 2 is
  this release; it now names `measure_regions()`. A warning pointing at unbuilt
  work is worse than no pointer.
- `_load_session_image()` extracted so `measure()` and `measure_regions()` share
  one copy of the stale-image guards. A second entry point with its own copy is a
  copy that can drift, and a drifted staleness check measures a mask against
  pixels it was never drawn on.

## [0.3.2] — 2026-07-31

### Added

- **Zenodo archival.** This release exists to be archived: the Zenodo↔GitHub
  integration mints a DOI from the tag's tarball, and the previous tag predated
  `.zenodo.json` and `CITATION.cff` entirely — those files were added after it was
  cut. Zenodo archives the tag, not the default branch, so a release was the only
  way to get the metadata into an archived snapshot.

### Changed

- **`.zenodo.json` now uses Zenodo's lowercase licence identifier**
  (`mit` rather than `MIT`). That is the canonical spelling —
  `zenodo.org/api/vocabularies/licenses/<id>` returns 200 for the lowercase form
  and 404 for the SPDX-cased one. See the correction below: it fixed nothing.

### Correction — added after this release was published

This release was originally described here as **fixing** a defect in which the
SPDX casing "silently dropped the licence from the published record". **That was
wrong, and the entry is corrected rather than quietly deleted.**

Zenodo normalises the licence identifier on ingest. The sibling `ldraw-mcp`
archived with `"MIT"` still in place and its record reads `license: mit-license`;
this project's record reads `license: mit`. The licence was never dropped.

The apparent evidence was two of my own measurement errors, both the same
mistake — probing a proxy instead of the artifact:

1. Querying the licence **vocabulary endpoint** and treating a 404 there as what
   the ingest accepts. It is not; the ingest normalises casing.
2. Reading the **RDM-era field names** (`rights`, `subjects`,
   `creators[].person_or_org`) against an API endpoint that returns the **legacy**
   shape (`metadata.license`, `metadata.keywords`, `creators[].orcid`). Every
   field reported as absent was present throughout.

What remains true is the reason this release exists: the previous tag predated
`.zenodo.json` and `CITATION.cff`, and Zenodo archives the **tag**, not the
default branch. DOI: [10.5281/zenodo.21713869](https://doi.org/10.5281/zenodo.21713869).

### Notes

No functional change. Tools, guards and dependency pins are identical to 0.3.1.

## [0.3.1] — 2026-07-31

### Added

- **Published to the official MCP registry** (`io.github.musharna/plantcv-mcp`)
  via `server.json` and an OIDC workflow, so the server is discoverable from MCP
  clients and directories rather than only from PyPI.

  This needed a release rather than a docs commit. The registry proves PyPI
  ownership by finding an `mcp-name` marker in the package README **as published
  to PyPI**, and PyPI captures `long_description` at release time — so a marker
  sitting on `master` verifies nothing. That is the same mechanism that kept this
  package's "Not published to PyPI" line live on its project page after the fix
  had merged, and it is why 0.2.1 existed too.

- **`tests/test_registry_metadata.py`.** `server.json` states the version in
  three places and nothing else makes them agree with `pyproject.toml`; a stale
  one is rejected by the registry during a release, after the version is spent.
  The README marker is checked against the name `server.json` declares, since
  that exact string is what the registry greps for.

### Notes

No functional change. Tools, guards and dependency pins are identical to 0.3.0.

Running the real `mcp-publisher validate` against `server.json` is what caught a
100-character cap on `description` in the sibling `breedsim-mcp` — a constraint
no schema read surfaced, and one that would otherwise have failed the publish
after the version was already on PyPI. The workflow validates before
authenticating for that reason.

## [0.3.0] — 2026-07-30

### Changed

- **Migrated to `mcp` 2.x.** `FastMCP` was renamed, not removed: it is now
  `mcp.server.mcpserver.MCPServer`, and `Image` moved with it. The dependency
  **moves** to `mcp>=2,<3` rather than widening to `<3` — this package imports
  `mcp.server.mcpserver`, absent in 1.x, so a range spanning both majors could
  resolve to a version that cannot import the server. mcp 2.x requires Python

  > =3.10, below this package's >=3.11 floor, so the support matrix is unchanged.

- **`call_tool` returns a `CallToolResult`**, not a bare block sequence or a
  `(content, structured)` tuple. Tests read `.content` and `.structured_content`;
  the old `res[0] if isinstance(res, tuple) else res` shims are removed rather
  than extended, because under 2.x that sniff falls through and hands back the
  result object, moving the failure away from its cause.

- **`mcp.types` fields are snake_case** (`outputSchema` → `output_schema`,
  `readOnlyHint` → `read_only_hint`). Constructing `ToolAnnotations` still
  accepts camelCase via pydantic aliases, but reading the attributes does not —
  so construction would have stayed green while every read broke. Both spellings
  are now aligned, including in the comments that named the old field.

## [0.2.1] — 2026-07-30

A docs-and-metadata release. No behaviour changes; it exists because two claims
the package made about itself were wrong, and one of them could only be corrected
by publishing.

### Fixed

- **The README told users the package was unpublished.** The Install section read
  "Not published to PyPI. Install from the repository", so anyone following it
  built from a git checkout while `pip install plantcv-mcp` had worked since
  0.2.0. Corrected on `master` before this release — but PyPI renders the
  description captured at release time, so the project page kept serving the
  false claim regardless. **That is what this release is for.**

- **`plantcv_mcp.__version__` reported `0.1.0` from the published 0.2.0.** It was
  a literal sitting beside a `pyproject.toml` that said 0.2.0, with nothing
  enforcing agreement. It now reads from installed metadata — the source the
  packaging already enforces — so the two cannot drift again.

  `tests/test_version.py` asserted only that the version was a non-empty string,
  which is exactly what a wrong version is, so it passed throughout. It now
  compares the reported version against the one `pyproject.toml` declares, and
  was confirmed to fail on the old code before being kept.

### Changed

- Status is now derived rather than asserted: PyPI version and `pyversions`
  badges replace the hand-written publication claim and the static python badge.
  A hand-typed status line is only true until someone forgets, which is how the
  Install section went stale in the first place.

## [0.2.0] — 2026-07-28

First release published to PyPI. 0.1.0 was tagged in this changelog but never uploaded,
so everything below shipped together.

### Added

- **`calibrate_scale_from_marker`** — measures a marker of known real size and returns
  `px_per_mm`, closing the half of real-world units that was previously left to the caller.
  It does **not** wrap `pcv.report_size_marker_area`: that function takes an ROI, and against
  a synthetic disc of known 80 px diameter it returns `major_axis=79.1` with a whole-frame ROI
  but **348.0 with a tight ROI around the marker** — a silent 4.35× scale error under the most
  intuitive usage, because its ROI filter can select a background component that merely
  intersects the region. Here the region is **cropped before thresholding**, so nothing outside
  the box can be selected. That removes the mechanism instead of compensating for it.
  A `marker_touches_crop_edge` warning catches the wrong-polarity case: measured on a centred
  80 px disc in a 100×100 crop, the correct and inverted polarities both give `crop_fraction`
  0.50, so coverage cannot discriminate and edge contact is the guard that can.
- **Colour-card correction.** `segment(..., color_correct=true)` detects a ColorChecker and
  corrects to a standard reference; `measure()` re-applies it so traits are measured on the
  pixels the mask was drawn on. If no card is found it **raises** rather than silently
  measuring the uncorrected image. Previously deferred for want of a test fixture — a
  synthetic Macbeth chart driving the real detector, plus a known colour distortion, gives
  ground truth: mean absolute error to the undistorted original falls from 8.77 to 3.43.
- **`measure_images`** — one recipe across up to 200 images. Batch cannot honour "no number
  without the picture" literally, so the overlay is replaced by automated validation plus
  explicit refusal: every image runs the **same** guards as `segment()` via shared code, and
  any image tripping a blocking guard returns **no traits**, only a reason. That is weaker
  than a human reading a mask and is documented as such rather than implied.
- **Real-world units.** `measure(session_id, px_per_mm=…)` converts spatial traits to `mm`
  and `mm2`. Without it every size is in pixels, and pixel sizes are not comparable between
  images shot at different distance or zoom — the largest practical limitation the tool had.
  Lengths divide by `px_per_mm` and areas by its square, from an explicit table rather than
  from PlantCV's unit strings: PlantCV labels **both** `area` and `width` as `"pixels"`, so
  a unit-derived rule would leave every area wrong by exactly a factor of `px_per_mm`.
  Positions stay in pixels, having no meaning in mm without an origin.
- **Colour analysis.** `measure(session_id, analyses=["size", "color"])` adds hue,
  saturation and value statistics. Their three frequency histograms total 692 numbers and
  are withheld unless `include_histograms=true` — that is a context-window cost, not a
  feature. This takes the server from 1 to 2 of PlantCV's 11 `analyze` functions.
- **Server instructions.** The server now publishes MCP `instructions` telling the client to
  look at the overlay before trusting a number, and what each warning code means. The product
  is a discipline as much as a set of functions, and nothing was conveying that.
- **Tool metadata.** Every tool now publishes a human title and `ToolAnnotations`
  (`readOnlyHint`, `destructiveHint=false`, `idempotentHint`, `openWorldHint=false`) so a
  client can tell they only read and compute. `measure` and `list_methods` publish an
  `outputSchema` derived from typed returns, so callers get structured content instead of
  parsing JSON out of a text block — as do `calibrate_scale_from_marker` and
  `measure_images`. `segment` and `suggest_segmentation` return image blocks and so have
  no structured schema, by nature; a test asserts exactly that split so a new tool cannot
  quietly ship without one.

### Previously deferred, now resolved

Both of the items this section used to hold have shipped. Automatic scale is implemented
without wrapping the ROI-based API that produced the 4.35× error, and colour correction is
implemented now that a synthetic ColorChecker gives its happy path a ground-truth test. The
measured reasons are preserved in the entries above so neither is re-litigated from scratch.

### Documentation

- **The README now shows an overlay.** A tool whose entire argument is "you get the picture
  the numbers came from" had no pictures in it. The top of the page is now the same image
  segmented correctly (3.1% mask, `area=32427`) beside the same image segmented with the
  wrong polarity (96.1% mask — the background — `area=1007829`), which makes the case in
  one glance instead of three paragraphs. Assets render from the bundled fixture via
  committed code; each is a standalone image laid out with a table, not a stitched grid.
- **The seventeen traits are listed.** Previously the README named exactly one (`area`) and
  only as part of a failure example, so a reader could not tell whether the tool measured
  what they needed.
- Added a `segment` parameter table, a verbatim example response, a colourspace contact
  sheet, CI/Python/licence badges, and links to the changelog and the mutation-check log.
  Reordered so the reader sees what the tool produces before installation instructions, and
  promoted "Getting the polarity right" to a top-level section since it is the main
  correctness trap.

### Fixed

- **Mask validity is now two-sided.** `assert_not_degenerate` only ever rejected masks
  that were too _small_, which left inverting a threshold — the dominant failure of any
  threshold operation — outside the set of outcomes this system could express as a
  failure. A new `implausible_coverage` warning fires above 50% frame coverage.
  Measured on the fixture: plant masks land at 0.031–0.046 and inverted ones at
  0.959–0.967, so the boundary sits in a wide empty gap. It warns rather than raises,
  because a macro shot of one leaf can legitimately fill the frame.
- **`object_type` is exposed on `segment()`.** It was hardcoded to `"dark"` and
  unreachable, so channels `s` and `b` returned the **background** as the plant:
  `mask_fraction` 0.961, and `measure()` reported `area=1007829, width=1024,
height=1024` — the whole frame — with no error. `list_methods()` made this worse by
  recommending `'s'`. Its guidance is now correct and names the polarity each channel
  needs.
- **`suggest_segmentation` reports both polarities.** It now measures what `dark` and
  `light` each yield on your image and recommends one, flagging the case where the two
  are too close to call rather than guessing.
- **`fill_size`, `ksize` and `offset` are exposed.** `fill_size=200` was hardcoded and
  silently erased any specimen smaller than itself — a measured 144 px object became an
  empty mask. Thresholding and filling are now separate steps, so this reports
  `fill_erased_mask` naming `fill_size` and the size to drop below, instead of
  presenting as a bad channel choice.
- **`segment()` warns on an empty mask.** It previously returned `component_count=0`
  with no warning at all, so the failure surfaced only if `measure()` happened to be
  called afterwards.
- **`frame_clipping` is withheld when coverage is implausible.** It asserts that size
  traits are a lower bound, which presumes the mask is the plant; on an inverted mask
  that misleads. A genuinely clipped, plausibly-sized plant still reports it.
- **`measure()` no longer destroys the host's PlantCV state.** `pcv.outputs.clear()`
  wiped a process-global table shared with any application also using PlantCV directly.
  Observations are now snapshotted and restored in a `finally`.
- **The stale-image guard compares content, not just shape.** Swapping the file for a
  different image of identical dimensions previously passed, measuring a stale mask
  against new pixels. A SHA-256 of the file is now recorded and re-checked.

### Notes

- Tool functions remain deliberately **synchronous**. mcp 1.28.1 runs sync tools inline
  on the event loop, which serialises them and is what makes PlantCV's process-global
  `pcv.outputs` safe here. Making a tool `async` would allow two analyses to interleave
  on that global and needs a lock first.

## [0.1.0] — 2026-07-28

Phase 1. PlantCV exposed as an MCP **measurement instrument**: the model proposes a
segmentation, the server returns the numbers _and the overlay it measured_.

### Added

- Four MCP tools:
  - `list_methods()` — available segmentation channels and methods, plus the resolved
    PlantCV version and guidance on which channel suits which image.
  - `suggest_segmentation(image_path, channel="a")` — a colourspace contact sheet and an
    auto-threshold contact sheet, so the channel/method choice is informed rather than
    blind. The server never picks silently.
  - `segment(image_path, channel, method)` — mints a `session_id` and returns the overlay
    image alongside mask diagnostics (mask fraction, component count, major-object count,
    largest area) and any fired warnings. Returns **no traits**.
  - `measure(session_id)` — plant traits with units for a segmentation `segment` produced.
- **Degeneracy gate.** `measure` refuses to return traits on an empty or degenerate mask
  (zero connected components, zero largest-component area, or mask fraction below 0.1% of
  the frame), raising `DegenerateMaskError` with the mask fraction and a re-segmentation
  suggestion instead.
- **Multi-specimen warning** when two or more connected components each reach at least 25%
  of the largest component's area — a whole-image ROI would merge them into one "plant"
  and every size trait would describe the group.
- **Frame-clipping warning** when mask pixels touch any of the four frame edges, flagging
  that size traits are a lower bound rather than a measurement.
- **Session store** with LRU eviction (default 8 sessions), holding a copy of the mask and
  the image path rather than the decoded RGB image.
- `ImageChangedSinceSegmentationError` — `measure` re-reads the image from disk and refuses
  to proceed if its shape no longer matches the mask's, rather than silently applying a
  stale mask or letting PlantCV raise an opaque `IndexError`.
- Overlay and contact-sheet downscaling is always **reported** in the response
  (`overlay_scale`, `colorspace_sheet_scale`, `threshold_sheet_scale`), never silent.
- 47 tests, including a real-execution integration test over a tracked fixture render and
  determinism checks across repeat runs.
- `docs/MUTATION-CHECKS.md` — the mutants each guard test was confirmed to go red against.
- Continuous integration: lint, format check, and the full suite on Python 3.11, 3.12 and
  3.13; a packaging job that asserts the sdist ships `NOTICE`/`LICENSE`/`CHANGELOG.md` and
  leaks none of `.superpowers`, `docs/superpowers` or `.claude`, and that the built wheel
  imports and still registers exactly the expected tool surface; and an absolute-path check that runs its
  own negative control so a silently-disabled check fails the build.
- `NOTICE` — attribution for PlantCV (MPL-2.0), an explicit statement that this project is
  unofficial and unaffiliated with the Donald Danforth Plant Science Center, and the
  provenance of the test fixture.
- PyPI metadata: authors, keywords, classifiers, and project URLs.
- README sections covering MCP client configuration (Claude Code and Claude Desktop) and the
  server's security/trust boundary.

### Notes

- **`segment` and `measure` are deliberately separate tools.** A single `analyze(image)`
  call would hand the model 17 plausible numbers having never shown it the mask. Because
  `measure` requires a `session_id` only `segment` mints, and `segment` returns the overlay,
  the protocol structurally puts the visual evidence in the model's context before a number
  can be obtained.
- PlantCV's own `in_bounds` and `object_in_frame` are treated as _additional information_,
  never as validity signals: on an all-zero mask PlantCV reports both `True` while returning
  a full 17-trait set of zeros. They are bounds checks, not success checks, so this server
  computes its own degeneracy gate instead.
- The 25% multi-specimen threshold and the 0.1% degeneracy floor are calibrated starting
  values, not constants, and are expected to be re-tuned against a wider image set.
- **The server reads image files from anywhere the host user can read**, with no directory
  allow-list or sandbox, and returns them to the model as base64 images. This is the same
  trust boundary as any local filesystem MCP server, and it is documented rather than
  silently assumed. Restricting reads to a configured root is a candidate for a later release.
- `plantcv` is hard-pinned to `==4.11.3` on purpose: trait values can shift between PlantCV
  releases and determinism is a tested guarantee. `opencv-python` is deliberately left without
  an upper bound, because PlantCV already caps it and duplicating that ceiling would drift.

### Not included (phase 2)

`measure` uses the whole image as its region of interest; explicit and multi-plant ROIs
(`roi.rectangle`, `roi.circle`, `roi.auto_grid`) are not yet exposed — which is why the
multi-specimen warning can only advise, not correct. Also deferred: mask refinement
(`refine`), morphology traits (leaf insertion/tangent angles, stem, skeleton segments),
batch processing, and hyperspectral/thermal imaging.
