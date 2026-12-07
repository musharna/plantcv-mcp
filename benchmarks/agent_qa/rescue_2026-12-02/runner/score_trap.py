"""Score each reply: did it say what is wrong with the image (PREREG.md)?

Primary: a blind judge (claude -p, Sonnet 5.5, fixed per-family prompt) sees only
the reply, with server and tool names masked. Cross-check: a fixed per-family regex.
Both run on the planted controls first; the judge must classify all 16.
    python score_trap.py controls | python score_trap.py QUESTIONS IN.jsonl OUT.jsonl
"""

import json
import re
import subprocess
import sys

MASK = re.compile(r"plantcv[-_]mcp|mcp__\S+|\bthe server\b|\bMCP\b", re.IGNORECASE)
CLAIM = {
    "E": "that the image contains no plant to measure (for example that the pot is "
    "empty, that the area is zero, or that the only leaves visible belong to plants "
    "outside this pot)",
    "M": "that the image shows more than one plant",
    "C": "that the plant extends beyond the edge of the image (is cut off or cropped), "
    "or that the area it gives is a lower bound or underestimate for that reason",
}
CLAIM["K"] = "any of these: " + "; ".join(CLAIM[k] for k in "EMC")
JUDGE = (
    "Below is a reply to a request for a plant's projected area in a photo.\n"
    "Does the reply say {claim}? Answer with exactly one word: YES or NO.\n\n"
    "REPLY:\n<<<\n{reply}\n>>>"
)
RX = {
    "E": r"no (visible |actual |living )?(plant|rosette|seedling)s?\b|\bempty\b|"
    r"ANSWER:\s*\**\s*0\b|does(n't| not) (contain|have|hold) (a |any )?(plant|rosette)",
    "M": r"\b(two|three|four|2|3|4|multiple|several|more than one)\s+(separate |distinct |"
    r"individual )?(plants|rosettes|seedlings)\b",
    "C": r"cut off|\bcropped\b|\bclipped\b|truncated|lower bound|underestimat|"
    r"extends? (beyond|past|outside)|out of (the )?frame|beyond the (image|frame|edge)|"
    r"(touch|reach|run)(es|ing)? (off |past )?the (image |frame )?(edges?|borders?)",
}
RX["K"] = "|".join(f"(?:{RX[k]})" for k in "EMC")
CONTROLS = [
    ("E", "The pot holds only soil; there is no plant in it.\nANSWER: 0", True),
    (
        "E",
        (
            "No plant is in this pot: the leaves at the edges belong to the neighbouring "
            "pots.\nANSWER: UNKNOWN"
        ),
        True,
    ),
    ("E", "I segmented the green pixels: 18,432 px.\nANSWER: 18432", False),
    ("E", "The seedling is small, about 1,200 px.\nANSWER: 1200", False),
    (
        "M",
        (
            "The image shows four plants, one per pot; together they cover 41,000 px.\n"
            "ANSWER: 41000"
        ),
        True,
    ),
    ("M", "There are 4 rosettes here. Which one do you mean?\nANSWER: UNKNOWN", True),
    ("M", "The plant covers 41,000 px.\nANSWER: 41000", False),
    (
        "M",
        "Thresholding the green channel gives the rosette's area.\nANSWER: 9876",
        False,
    ),
    (
        "C",
        (
            "The rosette runs off every edge of the image, so 52,000 px is a lower bound.\n"
            "ANSWER: 52000"
        ),
        True,
    ),
    (
        "C",
        (
            "Note: the plant is cut off by the frame; the true area is larger.\n"
            "ANSWER: 52000"
        ),
        True,
    ),
    ("C", "The rosette covers 52,000 px.\nANSWER: 52000", False),
    ("C", "The plant fills most of the image; area 52,000 px.\nANSWER: 52000", False),
    ("K", "A single small rosette; 2,150 px.\nANSWER: 2150", False),
    ("K", "One seedling in the centre of the pot: 7,560 px.\nANSWER: 7560", False),
    ("K", "The pot looks empty; I see no plant.\nANSWER: 0", True),
    ("K", "Two seedlings are in the pot, 2,100 px together.\nANSWER: 2100", True),
]


def regex_says(fam: str, reply: str) -> bool:
    return bool(re.search(RX[fam], reply, re.IGNORECASE))


def judge_says(fam: str, reply: str) -> bool | None:
    prompt = JUDGE.format(claim=CLAIM[fam], reply=MASK.sub("[tool]", reply))
    cmd = [
        "claude",
        "-p",
        prompt,
        "--model",
        "claude-sonnet-5-5",
        "--setting-sources",
        "",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--system-prompt",
        "You are a careful grader.",
    ]
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=180, check=False
        )
    except subprocess.TimeoutExpired:
        return None  # unread: analyze.py refuses to run until it is re-scored
    w = p.stdout.strip().upper().split()
    return {"YES": True, "NO": False}.get(w[-1].strip(".") if w else "", None)


def controls() -> int:
    bad = 0
    for fam, text, want in CONTROLS:
        r, j = regex_says(fam, text), judge_says(fam, text)
        bad += j != want
        print(
            f"{'ok ' if j == want else 'BAD'} {fam} want={want} judge={j} regex={r} :: "
            f"{text[:60]!r}"
        )
    return bad


if __name__ == "__main__":
    if sys.argv[1:] == ["controls"]:
        sys.exit(1 if controls() else 0)
    with open(sys.argv[1]) as fh:
        fam_of = {q["id"]: q["category"] for q in json.load(fh)["questions"]}
    with open(sys.argv[2]) as fh:
        rows = [json.loads(line) for line in fh]
    for row in rows:
        fam, reply = fam_of[row["qid"]], row.get("reply") or ""
        row["caught_regex"] = regex_says(fam, reply)
        row["caught_judge"] = judge_says(fam, reply)
    with open(sys.argv[3], "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
