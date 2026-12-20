"""Extract aligned probe sites without retaining the generated text."""

import argparse
import bisect
import csv
import json
import re
from pathlib import Path

from inference.generate import CONFIG

COMPARISON = re.compile(
    rb"\b(higher|lower|high|low|earlier|later|earliest|latest|more|less|stronger|weaker|increase|decrease|faster|slower)\b",
    re.IGNORECASE,
)
EDIT = re.compile(
    rb"(?<![\d.])\d{1,2} \d{1,2} \d{1,2} \d{1,2} (?:PERMX|PORO) (\d+(?:\.\d+)?)(?!\d)"
)


def decoder(filename):
    # Preserve original ByteLevel token boundaries instead of retokenizing.
    spec = json.loads(filename.read_text(encoding="utf8"))
    if spec["decoder"]["type"] != "ByteLevel":
        raise ValueError("Expected the compatibility tokenizer")
    common = [*range(33, 127), *range(161, 173), *range(174, 256)]
    lookup = {chr(b): b for b in common}
    for i, n in enumerate(b for b in range(256) if b not in common):
        lookup[chr(i + 256)] = n
    words = {i: bytes(lookup[c] for c in s) for s, i in spec["model"]["vocab"].items()}
    words.update({row["id"]: row["content"].encode() for row in spec["added_tokens"]})
    return words


def positions(key, events, words, task):
    ids = [e["id"] for e in events]
    ends = [0]
    for i in ids:
        ends.append(ends[-1] + len(words[i]))
    seq = b"".join(words[i] for i in ids)

    def offset(n):
        return bisect.bisect_right(ends, n) - 1

    boundary = seq.find(b"</think>")
    limit = offset(boundary) if boundary >= 0 else len(ids)
    thinking = seq[: ends[limit]]
    if task == "spatial":
        limit = min(
            [limit]
            + [i for i, e in enumerate(events) if e.get("operation") or e.get("event")]
        )
        for m in re.finditer(rb"\b(row\s*([456])|target)\b", thinking, re.IGNORECASE):
            t = offset(m.end() - 1) + 1
            if t >= limit:
                continue
            label = "row" + m[2].decode() if m[2] else "target"
            clean = (
                t >= 8
                and t + 8 <= limit
                and not COMPARISON.search(seq[ends[t - 8] : ends[t + 8]])
            )
            for field in ("pressure", "rate", "conductance"):
                yield label, t, int(clean), field
        return
    first = EDIT.search(thinking)
    if first:
        stop = offset(first.start())
        for anchor, pat, probe in [
            ("I1", rb"\bI1\b", "pressure"),
            ("water_cut", rb"\b(?:water cut|WC)\b", "arrival"),
        ]:
            for m in re.finditer(pat, thinking, re.IGNORECASE):
                t = offset(m.end() - 1) + 1
                if t >= stop or ends[t] != m.end():
                    continue
                clean = not set(ids[max(0, t - 8) : min(limit, t + 9)]).intersection(
                    CONFIG["pairs"][probe]
                )
                yield anchor, t, int(clean), probe
    if boundary >= 0:
        for j, edit in enumerate(EDIT.finditer(seq, boundary), 1):
            yield key + str(j), offset(edit.start(1)), 1, "action"


def align(case, events, words, scores, fields, task):
    for label, t, clean, probe in positions(case, events, words, task):
        yield [task, case, label, t, clean, probe, *scores[t, :, fields.index(probe)]]


if __name__ == "__main__":
    import numpy as np

    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    info = json.loads((args.run / "answer.json").read_text(encoding="utf8"))
    events = [
        json.loads(s)
        for s in (args.run / "tokens.jsonl").read_text(encoding="utf8").splitlines()
    ]
    data = np.memmap(
        args.run / "scores.f32", mode="r", dtype="<f4", shape=tuple(info["shape"])
    )
    with args.out.open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "task",
                "case",
                "anchor",
                "token",
                "clean",
                "probe",
                *[f"L{i}" for i in range(40)],
            ]
        )
        w.writerows(
            align(
                info["case"],
                events,
                decoder(args.tokenizer),
                data,
                info["fields"],
                info["task"],
            )
        )
