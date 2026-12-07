"""List trays 033/034's members and fetch the harvest sheet, for build.py.

Reads only the zip directories (range requests through field_2026-10-24/fetch.py).
    python fetch_members.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "field_2026-10-24"))
import fetch

DATA = Path.home() / "plantcv-mcp-artifacts" / "rescue-2026-12-02" / "data"

if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    names = fetch.open_archive("images_and_annotations.zip").namelist()
    out = {
        t: sorted(
            n
            for n in names
            if n.startswith(f"images_and_annotations/PSI_Tray{t}/tv/")
            and n.endswith(".png")
        )
        for t in ("033", "034")
    }
    (DATA / "members_033_034.json").write_text(json.dumps(out, indent=1))
    sheet = fetch.open_archive("harvested_plant_data.zip").read(fetch.HARVEST)
    (DATA / "AT20_graphed_GT.xlsx").write_bytes(sheet)
    print({t: len(v) for t, v in out.items()})
