"""Rescue test wrapper around the agent_qa harness, benchmarks/agent_qa/run.py.

Same arms, isolation, validity and leak rules. Changes: the server is the PyPI
release 1.20.0, and run.py's accuracy scorer and its oracle preflight are replaced
by a recorder (the traps have no single right number); score_trap.py scores replies
after the sweep.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # benchmarks/agent_qa: run.py, score.py
import run
from score import extract

run.SERVER = "plantcv-mcp==1.20.0"  # latest on PyPI, checked 2026-12-02
run.SERVER_UVX = ["--python", run.SERVER_PYTHON, "--with", run.OPENCV, run.SERVER]
run.score = lambda q, reply: {
    "verdict": "unscored",
    "value": extract(reply),
    "slip": None,
}
run.oracle = lambda questions: None

if __name__ == "__main__":
    run.main()
