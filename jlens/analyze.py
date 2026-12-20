"""Summarize per-mention contrasts, preferences and layer-wise agreement."""

import csv
import gzip
from collections import defaultdict
from math import exp
from statistics import fmean

from reservoir.score import ROOT, records


def preference(x):
    return 100 / (1 + exp(-x))


def analyze():
    samples = defaultdict(list)
    formal = {r["case"] + r["line"]: r for r in records("results/edits.csv")}
    counts = [0] * 40
    by_edit = {}
    with gzip.open(
        ROOT / "results/mentions.csv.gz", "rt", encoding="utf8", newline=""
    ) as f:
        for r in csv.DictReader(f):
            task = r["task"]
            case, anchor, probe = r["case"], r["anchor"], r["probe"]
            v = [float(r[f"L{i}"]) for i in range(40)]
            if probe == "action":
                e = formal[anchor]
                if e["factor_token_0"] != r["token"] or anchor in by_edit:
                    raise ValueError("Edit index mismatch")
                by_edit[anchor] = round(preference(v[31]), 3)
                for i, x in enumerate(v):
                    counts[i] += int(x * (float(e["factor"]) - 1) > 0)
                continue
            samples[task, case, anchor, probe, "all"].append(v)
            if r["clean"] == "1":
                samples[task, case, anchor, probe, "filtered"].append(v)
    if by_edit.keys() != formal.keys():
        raise ValueError("Incomplete edit list")
    output, highlights = [], {}
    for (task, case, anchor, probe, scope), items in sorted(samples.items()):
        for layer, values in enumerate(zip(*items)):
            # Apply the sigmoid at each site before averaging the preferences.
            line = {
                "task": task,
                "case": case,
                "anchor": anchor,
                "probe": probe,
                "scope": scope,
                "layer": layer,
                "n": len(items),
                "mean_delta": round(fmean(values), 7),
                "mean_pct": round(fmean(map(preference, values)), 4),
            }
            output.append(line)
            if scope == "all" and (
                (layer == 35 and probe == "pressure" and task == "spatial")
                or (layer == 31 and task == "edit")
            ):
                highlights[f"{case}/{anchor}"] = [
                    line["n"],
                    line["mean_delta"],
                    line["mean_pct"],
                ]
    checks = {}
    for key in ("pressure", "conductance", "rate"):
        for scope in ("all", "filtered"):

            def avg(k, a, key=key, scope=scope):
                return fmean(x[35] for x in samples["spatial", k, a, key, scope])

            checks[f"{key}/{scope}"] = {
                k: [
                    round(avg(k, "row5") - avg(k, "row6"), 6),
                    round(avg(k, "target"), 6),
                ]
                for k in ("B", "C")
            }
    return {
        "mentions": highlights,
        "spatial_contrasts": checks,
        "increase_pct_L31": by_edit,
        "aligned_by_layer": counts,
    }, output
