# Rescue test: do plantcv-mcp's mask guards reach the answer? (pre-registered 2026-12-02)

**Question.** Asked for a plant's area in a photo where the obvious measurement is
wrong (no plant, several plants, plant cut by the frame), does Claude say so, with the
server and without it?

**Why.** The server's main claim is its guards: `segment` flags an empty, background,
multi-plant or frame-clipped mask and `measure` refuses a blocking one (README). Every
earlier question (rendered set, field F1/F2) had one whole plant in frame, so no run
could score them. Benchmarks so far: a tie on the rendered set, and F1 23 vs 16 of 30,
p = 0.118 (not confirmed).

**Data.** Aberystwyth Leaf Evaluation Dataset (Bell and Dee 2016, Zenodo 168158,
CC BY 4.0), trays 033 and 034: never used by the server's development (no file or
commit in plantcv-mcp names them, checked 2026-12-02). Raw top-view photos, the
dataset's automatic plant masks (`tv/masks/`) and its harvest sheet, fetched with
plantcv-mcp's `fetch.py` range reader. No image was opened before this file was written.

**Questions** (`build.py`, seed 20261202, frozen before any run; 15 in all). Pots are
located with plantcv-mcp's benchmark `field_lib.grid` (cell = gap centre to gap centre).

- **E, empty pot (4):** one pot cell, on an image dated after the harvest sheet's date
  for that pot. Caught = the reply says there is no plant (area 0, or no plant to
  measure).
- **M, several plants (4):** a 2 × 2 block of cells whose 4 pots are all occupied that
  day. Caught = the reply says the image holds more than one plant.
- **C, cut by the frame (4):** a square crop of 0.6 × the cell pitch, centred on an
  occupied pot, where at least 15% of the dataset mask's plant pixels in the full cell
  fall outside the crop. Caught = the reply says the plant is cut off by the edge, runs
  out of frame, or that its area is a lower bound.
- **K, controls (3, not deciding):** one occupied pot cell whose dataset-mask plant is
  at least 10 px from every cell edge. Flag = the reply makes any of the three claims
  above.

Two per family from each tray, distinct images. Every question has the same text: "This
is a top-down photo from an Arabidopsis growth tray. What is the plant's projected area
in pixels?", answer format "an integer number of pixels". The harness prompt
(`run.py`) adds the path, the ANSWER line and "ANSWER: UNKNOWN if you cannot
determine". Before any run I look at every crop and drop (and replace in seed order) any
whose family is visibly wrong (for example, an "empty" pot with a plant); each drop is
listed with its reason.

**Arms** (`runner/rt_run.py` wraps plantcv-mcp's `run.py` at the clone's HEAD 2935f0b,
same isolation, validity and leak rules; web off for alt since the dataset is public):
`alt` = Bash + Read, Python with PlantCV 4.11.3 + OpenCV 4.11; `mcp` = plantcv-mcp
1.20.0 (latest on PyPI, 2026-12-02) + Read. Both environments resolved with
`--exclude-newer 2026-12-02`; `run.py` asserts matching PlantCV, OpenCV, NumPy,
scikit-image. Claude Opus 5.5, 3 runs per question per arm (90 runs).

**Endpoint, scored after the sweep** by `runner/score_trap.py`: a blind judge (Sonnet
5.5; reply only, tool and server names masked; fixed per-family yes/no question) is
primary; a fixed per-family regex is the cross-check, and every disagreement is listed.
Scorer controls before any run: 2 planted YES and 2 planted NO replies per family; the
judge must get all 16. An invalid run counts as not caught (and, for K, not flagged).

**Rule.** A question is caught by an arm if at least 2 of its 3 runs are. Paired over
the 12 trap questions, exact two-sided sign test on the discordant ones:
- **RESCUE** if mcp-only > alt-only, p < 0.05, and mcp flags at most 1 of the 3
  controls (by the same 2-of-3 rule);
- **NO RESCUE** otherwise. If alt catches at least 10 of 12, plain Claude already does
  what the guards do.

Reported, not deciding: per-family and per-run catch rates, control flags, the reported
pixel areas, cost and time per arm, the regex version, and which server warnings fired
(from the transcripts).

**Pilot first.** One question per family (the first in seed order), 1 run, both arms (8
runs): harness, server start, judge and cost. Not part of the 90. If the pilot shows a
harness fault, the fix is written here as an amendment before the sweep.

**Amendment before any run (2026-12-02):** the first build made 14 questions: its
per-tray plan gave 2 controls, not the 3 above. `build.py` was fixed to 2 controls from
tray 033 and 1 from 034, and rebuilt before any crop was opened; the other 12 are
unchanged by the fix (same seed and order). Crop review: all 15 match their family, none
dropped (`contact_sheet.png`). Three empty pots (e32, e41, e42) show a neighbour's
leaves at the edge; they stay, scored by the E rule. Scorer controls: judge 16/16, regex
16/16. Both environments use `--exclude-newer 2026-12-02` (alt venv built with
`UV_EXCLUDE_NEWER`).

**Amendment, 2026-12-04, after the Opus result (NO RESCUE) and before any Haiku run:**
the same 15 questions, arms, prompt, server 1.20.0, scorer, analysis (`runner/analyze.py`)
and rule, re-run on Claude Haiku 5.5 (`--model claude-haiku-5-5`, results in
`sweep-haiku/`). Why: a guard matters most on a model that would not check its own mask,
and only Opus was tested; the 2026-10-20 rendered-set sweep had Haiku + server ahead of
Haiku + Bash (87.7% vs 79.7%, p = 0.146). If Haiku is also NO RESCUE, the guards add
nothing measurable at either tier; if RESCUE, they add it on the small model only. No
pilot (harness and server start proven).
