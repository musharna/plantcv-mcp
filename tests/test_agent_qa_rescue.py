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
