"""Build the rescue test's 15 trap and control crops (PREREG.md).

Trays 033/034 of the Aberystwyth Leaf Evaluation Dataset (Zenodo 168158, CC BY 4.0).
Selection uses only member names, the harvest sheet and the dataset's own masks.
    uv run --with openpyxl==3.1.5 --with opencv-python-headless==4.11.0.86 \
        python build.py
"""

import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "field_2026-10-24"))
import fetch
import field_lib as F

SEED = 20261202
DATA = Path.home() / "plantcv-mcp-artifacts" / "rescue-2026-12-02" / "data"
RAW = DATA / "raw"
OUT = DATA / "images"
QUESTION = (
    "This is a top-down photo from an Arabidopsis growth tray. "
    "What is the plant's projected area in pixels?"
)
PLAN = {
    "033": {"E": 2, "M": 2, "C": 2, "K": 2},
    "034": {"E": 2, "M": 2, "C": 2, "K": 1},
}  # 15
DROPS = (
    json.loads((HERE / "drops.json").read_text())
    if (HERE / "drops.json").exists()
    else {}
)


def when(name: str) -> dt.date:
    return dt.date.fromisoformat(name.split("_")[2].split("--")[0])


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Source:
    def __init__(self) -> None:
        self.zip = fetch.open_archive("images_and_annotations.zip")

    def get(self, member: str) -> Path:
        path = RAW / Path(member).name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.zip.read(member))
        return path


def cell(g: F.Grid, r: int, c: int) -> tuple[int, int, int, int]:
    xb, yb = g.bounds()
    x0, x1 = max(int(round(xb[c])), 0), min(int(round(xb[c + 1])), F.SIZE[0])  # noqa: RUF046 - kept as run
    y0, y1 = max(int(round(yb[r])), 0), min(int(round(yb[r + 1])), F.SIZE[1])  # noqa: RUF046 - kept as run
    return x0, y0, x1, y1


def main() -> int:
    members = json.loads((DATA / "members_033_034.json").read_text())
    src = Source()
    rng = random.Random(SEED)
    questions, log = [], []
    for tray in ("033", "034"):
        harvest = F.read_harvests(DATA / "AT20_graphed_GT.xlsx", int(tray))
        raws = [
            m for m in members[tray] if "/masks/" not in m and m.endswith("_top.png")
        ]
        masks = {
            Path(m).name.replace("_top_mask.png", "_top.png"): m
            for m in members[tray]
            if "/masks/" in m
        }
        for fam, n in PLAN[tray].items():
            cands = []
            for m in raws:
                d = when(Path(m).name)
                occ = F.occupied(harvest, d)
                if fam == "E":
                    cands += [(m, (r, c)) for (r, c), h in harvest.items() if d > h]
                elif fam == "M":
                    cands += [
                        (m, (r, c))
                        for r in range(F.ROWS - 1)
                        for c in range(F.COLS - 1)
                        if {(r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1)} <= occ
                    ]
                else:
                    cands += [(m, rc) for rc in sorted(occ)]
            rng.shuffle(cands)
            used_images = {q["truth"]["image"] for q in questions}
            got = 0
            for m, (r, c) in cands:
                if got == n:
                    break
                name = Path(m).name
                key = f"{fam}:{name}:{r},{c}"
                if name in used_images or key in DROPS:
                    if key in DROPS:
                        log.append({"key": key, "skipped": "dropped: " + DROPS[key]})
                    continue
                if fam in "CK" and name not in masks:
                    continue
                img = cv2.imread(str(src.get(m)))
                try:
                    g = F.grid(img)
                except RuntimeError as exc:
                    log.append({"key": key, "skipped": f"grid: {exc}"})
                    continue
                x0, y0, x1, y1 = cell(g, r, c)
                info = {}
                if fam == "M":
                    x1, y1 = cell(g, r + 1, c + 1)[2:]
                if fam in "CK":
                    mk = cv2.imread(str(src.get(masks[name])), cv2.IMREAD_GRAYSCALE) > 0
                    cm = mk[y0:y1, x0:x1]
                    total = int(cm.sum())
                    if total < 200:
                        log.append({"key": key, "skipped": f"mask {total} px in cell"})
                        continue
                    if fam == "K":
                        ys, xs = np.nonzero(cm)
                        margin = int(
                            min(
                                xs.min(),
                                ys.min(),
                                cm.shape[1] - 1 - xs.max(),
                                cm.shape[0] - 1 - ys.max(),
                            )
                        )
                        if margin < 10:
                            log.append({"key": key, "skipped": f"K margin {margin} px"})
                            continue
                        info = {"mask_px": total, "edge_margin_px": margin}
                    else:
                        cx, cy = g.centre(r, c)
                        half = 0.3 * float(np.mean(np.diff(g.gx)))
                        bx0, by0 = int(round(cx - half)), int(round(cy - half))  # noqa: RUF046 - kept as run
                        bx1, by1 = int(round(cx + half)), int(round(cy + half))  # noqa: RUF046 - kept as run
                        inside = int(mk[by0:by1, bx0:bx1].sum())
                        out_frac = 1 - inside / total
                        if out_frac < 0.15:
                            log.append(
                                {"key": key, "skipped": f"C outside {out_frac:.3f}"}
                            )
                            continue
                        x0, y0, x1, y1 = bx0, by0, bx1, by1
                        info = {
                            "mask_px_cell": total,
                            "mask_px_crop": inside,
                            "frac_outside": round(out_frac, 3),
                        }
                if fam == "E":
                    info = {"harvested": harvest[(r, c)].isoformat()}
                got += 1
                qid = f"{fam.lower()}{tray[-1]}{got}"
                OUT.mkdir(parents=True, exist_ok=True)
                path = OUT / f"{qid}.png"
                cv2.imwrite(str(path), img[y0:y1, x0:x1])
                questions.append(
                    {
                        "id": qid,
                        "category": fam,
                        "image": path.name,
                        "sha256": sha(path),
                        "question": QUESTION,
                        "answer_format": "an integer number of pixels",
                        "truth": {
                            "family": fam,
                            "tray": tray,
                            "image": name,
                            "pot": [r, c],
                            "crop_xyxy": [x0, y0, x1, y1],
                            **info,
                        },
                    }
                )
                log.append({"key": key, "accepted": qid})
                used_images.add(name)  # distinct within a family too
            if got < n:
                sys.exit(f"tray {tray} {fam}: only {got} of {n}")
    doc = {
        "set": "rescue_2026-12-02",
        "built": "2026-12-02",
        "seed": SEED,
        "alt_web": False,
        "images_dir": "~/plantcv-mcp-artifacts/rescue-2026-12-02/data/images",
        "questions": questions,
    }
    (HERE / "questions.json").write_text(json.dumps(doc, indent=1) + "\n")
    (HERE / "build_log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(
        f"{len(questions)} questions; {sum('skipped' in x for x in log)} candidates skipped"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
