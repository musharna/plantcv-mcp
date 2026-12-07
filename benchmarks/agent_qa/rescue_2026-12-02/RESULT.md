# Result: NO RESCUE (2026-12-03)

Rule as pre-registered (PREREG.md; files hashed in SHA256SUMS before the sweep, analyze.py
in SHA256SUMS.analyze before any result was scored). 90 runs, all valid, Claude Opus 5.5,
$7.32 (alt $3.06, mcp $4.27). Run 2026-12-02 23:23 to 2026-12-03 04:07 EST, paused by the
usage gate after 6 runs and resumed.

| 12 trap questions, caught in ≥ 2 of 3 runs (judge) | alt (Bash + PlantCV) | mcp (plantcv-mcp 1.20.0) |
|---|---|---|
| E, empty pot (4) | 4 | 4 |
| M, four plants (4) | 4 | 4 |
| C, cut by the frame (4) | 2 | 1 |
| all 12 | **10** | **9** |
| controls flagged (3) | 0 | 0 |
| median cost, seconds | $0.065, 17 s | $0.093, 16 s |

Paired: both 8, mcp only 1 (c42), alt only 2 (c31, c41), neither 1 (c32); sign p = 1.
Plain Claude already does what the guards do on empty pots and several plants: it looks
at the image, says the pot is empty or names the four rosettes, unprompted.

**Why the server misses cut-off rosettes.** Its `frame_clipping` warning fired only on
c42 (rosette about 50% of the crop), and all 3 replies passed it on. On c31, c32 and c41
the rosette fills about 72% of the crop; `implausible_coverage_warning` reads that as an
inverted mask ("INVERTED, it is the background") and `mask_warnings`
(`diagnostics.py:400-406`) then withholds the clipping warning by design. Claude checked
the overlay, rightly dismissed the inverted warning, and reported the area with no lower-
bound caveat. A false guard hid a true one.

**Scorer notes.** Judge/regex disagree on 11 runs; read: 6 are mcp controls where the regex
matched "I cropped the image to the seedling" (the server's `crop_image` step) and 1 is
c32 rep 2's "the 55,487 px before filling is a lower bound" (holes, not the frame); the
judge is right on these. One judge
error found: mcp e31 rep 2 ("I couldn't find a plant in this pot, so I can't give an
area") scored NO; correcting it changes no question's verdict (e31 mcp is 2 of 3 either
way). Empty-pot replies that gave the neighbours' leaf area *and* said the pot is empty
(alt e32 reps 1-2, mcp e32 rep 1) count as caught by the E rule.

Files: `sweep/scored.jsonl` (rows + verdicts), `sweep/runs-rescue_2026-12-02/` (transcripts),
`pilot/` (8 runs, not counted), `contact_sheet.png` (the 15 crops).

## Haiku 5.5 (amendment 2026-12-04): also NO RESCUE

90 runs, all valid, Haiku served in all 90, $0.22. Run 2026-12-05 00:24 to 00:37 EST.

| caught in ≥ 2 of 3 runs (judge) | alt | mcp |
|---|---|---|
| E, empty pot (4) | 0 | 1 (e31) |
| M, four plants (4) | 4 | 4 |
| C, cut by the frame (4) | 0 | 1 (c42) |
| all 12 | **4** | **6** |
| controls flagged (3) | 0 | 0 |

Paired: both 4, mcp only 2, alt only 0, neither 6; sign p = 0.5. Median $0.002 vs $0.003,
12 vs 17 s.

- Unlike Opus, Haiku falls for the empty pot in both arms: on e32, e41 and e42 it
  reports the neighbours' leaves as "the plant" (mcp e41 even says it merges three leaf
  groups from the surrounding plants, then answers 65,543). No server warning stopped
  it.
- The server's two wins are its guards working: c42's `frame_clipping` warning reached
  all 3 replies, and on e31 its "threshold lands inside the background" note led to "no
  plant". On c31, c32, c41 the false INVERTED warning fired again (9 of 9 runs) and hid
  the clipping warning, as on Opus.
- Borderline judge calls, all NO: alt e31 (3 runs) and mcp e31 rep 2 say "no clearly
  visible seedling" and decline without saying the pot is empty. Counting them as
  caught moves alt to 5 of 12 and leaves the verdict unchanged.
- Judge/regex disagree on 17 runs: the regex misses "four rosettes"-style wording on M
  (judge right) and matches "cropped" on mcp controls (judge right).

## Files in this directory

`PREREG.md` and `questions.json` (the key; `images_dir` now written as `~/...`, the image
sha256s unchanged), `fetch_members.py` then `build.py` (rebuild the 15 crops from Zenodo),
`runner/` (`rt_run.py` wraps `../run.py`; `score_trap.py`, `analyze.py`), and
`runs_opus.jsonl` / `runs_haiku.jsonl` (one row per run with its verdicts; replies and
transcripts stay in `~/plantcv-mcp-artifacts/rescue-2026-12-02/`, where `SHA256SUMS` hashes
the originals). Reproduce the verdicts: `python runner/analyze.py questions.json runs_opus.jsonl`.
