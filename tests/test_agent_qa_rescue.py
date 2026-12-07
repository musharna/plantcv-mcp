"""The 2026-12-02 rescue record runs from its place in the repo and reads its own rows."""

import json
import subprocess
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "benchmarks/agent_qa/rescue_2026-12-02"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=D,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_wrapper_imports_the_harness_in_place():
    p = run("runner/rt_run.py", "--help")
    assert p.returncode == 0, p.stderr
    assert "--arms" in p.stdout


def test_analysis_reproduces_the_verdict_and_refuses_an_unread_one(tmp_path):
    ok = run("runner/analyze.py", "questions.json", "runs_opus.jsonl")
    assert ok.returncode == 0, ok.stderr
    assert "alt 10/12, mcp 9/12" in ok.stdout and "RESULT: NO RESCUE" in ok.stdout
    rows = [
        json.loads(line) for line in (D / "runs_opus.jsonl").read_text().splitlines()
    ]
    rows[0]["caught_judge"] = None
    bad = tmp_path / "runs.jsonl"
    bad.write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = run("runner/analyze.py", "questions.json", str(bad))
    assert p.returncode != 0
    assert "unread judge verdict" in p.stderr


def test_analysis_refuses_a_repeated_rep(tmp_path):
    rows = [
        json.loads(line) for line in (D / "runs_opus.jsonl").read_text().splitlines()
    ]
    first = rows[0]
    twin = next(
        r
        for r in rows
        if (r["arm"], r["qid"]) == (first["arm"], first["qid"]) and r is not first
    )
    twin["rep"] = first["rep"]
    bad = tmp_path / "runs.jsonl"
    bad.write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = run("runner/analyze.py", "questions.json", str(bad))
    assert p.returncode != 0
    assert "want [1, 2, 3]" in p.stderr


def _build(tmp_path, monkeypatch, images):
    """build.main() over stand-in members, harvest sheet, grid and pixels: one E
    question pair from tray 033, nothing from 034."""
    import datetime as dt
    import importlib.util

    import numpy as np

    spec = importlib.util.spec_from_file_location("rescue_build", D / "build.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    data = tmp_path / "data"
    data.mkdir()
    members = {"033": [f"x/PSI_Tray033/tv/{n}" for n in images], "034": []}
    (data / "members_033_034.json").write_text(json.dumps(members))
    early, late = dt.date(2015, 12, 20), dt.date(2016, 2, 1)
    harvest = {
        (r, c): early if (r, c) in {(0, 0), (0, 1)} else late
        for r in range(b.F.ROWS)
        for c in range(b.F.COLS)
    }

    class Source:
        def get(self, m):
            return tmp_path / m.rsplit("/", 1)[1]

    monkeypatch.setattr(b, "DATA", data)
    monkeypatch.setattr(b, "OUT", tmp_path / "images")
    monkeypatch.setattr(b, "HERE", tmp_path)
    monkeypatch.setattr(b, "DROPS", {})
    monkeypatch.setattr(b, "PLAN", {"033": {"E": 2}, "034": {}})
    monkeypatch.setattr(b, "Source", Source)
    monkeypatch.setattr(b.F, "read_harvests", lambda path, tray: harvest)
    grid = b.F.Grid(list(b.F.GAP_X), list(b.F.GAP_Y), [])
    monkeypatch.setattr(b.F, "grid", lambda img: grid)
    blank = np.zeros((b.F.SIZE[1], b.F.SIZE[0], 3), np.uint8)
    monkeypatch.setattr(b.cv2, "imread", lambda *a: blank)
    return b


def test_build_never_takes_two_questions_from_one_image(tmp_path, monkeypatch):
    import pytest

    two = [
        "PSI_Tray033_2016-01-03--12-45-28_top.png",
        "PSI_Tray033_2016-01-04--12-45-28_top.png",
    ]
    b = _build(tmp_path, monkeypatch, two)
    assert b.main() == 0
    qs = json.loads((tmp_path / "questions.json").read_text())["questions"]
    assert sorted(q["truth"]["image"] for q in qs) == two
    # one image holds two empty pots: the second must be refused, so E runs short
    (tmp_path / "one").mkdir()
    b = _build(tmp_path / "one", monkeypatch, two[:1])
    with pytest.raises(SystemExit, match="only 1 of 2"):
        b.main()
