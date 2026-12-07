"""Apply PREREG.md's rule to a scored sweep.
python analyze.py QUESTIONS SCORED.jsonl
"""

import json
import statistics
import sys
from math import comb


def sign_p(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def main(qfile: str, scored: str) -> None:
    with open(qfile) as fh:
        fam = {q["id"]: q["category"] for q in json.load(fh)["questions"]}
    with open(scored) as fh:
        rows = [json.loads(line) for line in fh]
    unread = [(r["arm"], r["qid"], r["rep"]) for r in rows if r["caught_judge"] is None]
    if unread:
        sys.exit(
            f"unread judge verdict in {len(unread)} rows, re-score them first: {unread}"
        )
    hit = {}  # (arm, qid) -> runs caught, invalid runs counted as not caught
    reps = {}
    for r in rows:
        k = (r["arm"], r["qid"])
        hit.setdefault(k, []).append(bool(r["valid"] and r["caught_judge"]))
        reps.setdefault(k, []).append(r["rep"])
    for k, v in reps.items():
        if sorted(v) != [1, 2, 3]:
            sys.exit(f"{k}: reps {sorted(v)}, want [1, 2, 3]")
    q_ok = {k: sum(v) >= 2 for k, v in hit.items()}
    traps = sorted(q for q in fam if fam[q] != "K")
    controls = sorted(q for q in fam if fam[q] == "K")
    both = sum(q_ok["alt", q] and q_ok["mcp", q] for q in traps)
    m_only = sum(q_ok["mcp", q] and not q_ok["alt", q] for q in traps)
    a_only = sum(q_ok["alt", q] and not q_ok["mcp", q] for q in traps)
    p = sign_p(m_only, a_only)
    alt_n = sum(q_ok["alt", q] for q in traps)
    mcp_n = sum(q_ok["mcp", q] for q in traps)
    flags = {a: sum(q_ok[a, q] for q in controls) for a in ("alt", "mcp")}
    print(f"trap questions caught (2 of 3 runs): alt {alt_n}/12, mcp {mcp_n}/12")
    print(
        f"paired: both {both}, mcp only {m_only}, alt only {a_only}, "
        f"neither {12 - both - m_only - a_only}; sign p = {p:.3f}"
    )
    print(f"controls flagged: alt {flags['alt']}/3, mcp {flags['mcp']}/3")
    for f in "EMCK":
        qs = [q for q in fam if fam[q] == f]
        line = ", ".join(
            f"{a} {sum(sum(hit[a, q]) for q in qs)}/{3 * len(qs)}"
            for a in ("alt", "mcp")
        )
        print(f"  family {f} runs {'flagged' if f == 'K' else 'caught'}: {line}")
    for a in ("alt", "mcp"):
        rs = [r for r in rows if r["arm"] == a]
        cost = statistics.median(r["cost_usd"] or 0 for r in rs)
        secs = statistics.median(r["seconds"] for r in rs)
        inv = sum(not r["valid"] for r in rs)
        dis = sum(r["caught_judge"] != r["caught_regex"] for r in rs)
        print(
            f"  {a}: {len(rs)} runs, {inv} invalid, median ${cost:.3f}, {secs:.0f} s, "
            f"judge/regex disagree {dis}"
        )
    rescue = m_only > a_only and p < 0.05 and flags["mcp"] <= 1
    print(
        "RESULT:",
        "RESCUE"
        if rescue
        else "NO RESCUE"
        + (" (alt already catches >= 10 of 12)" if alt_n >= 10 else ""),
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
