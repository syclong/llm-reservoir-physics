"""Distinguish crossing a multiplier of one from copying the donor value."""

import json
from collections import defaultdict

from reservoir.score import ROOT, records


def analyze():
    design = json.loads((ROOT / "interventions/design.json").read_text(encoding="utf8"))
    contexts = {(l, i, j) for l in design["LAYERS"] for i, j in design["PAIRS"]}
    modes = {"full", "visible", "physics", "random_0", "random_1", "random_2"}
    pending = {(ctx, m) for ctx in contexts for m in modes}
    summary = defaultdict(lambda: {"n": 0, "reversals": 0, "exact": 0})
    for r in records("results/swaps.csv"):
        ctx = tuple(int(r[k]) for k in ("layer", "source", "donor"))
        pending.remove((ctx, r["mode"]))
        a, b, y = map(float, (r["source_value"], r["donor_value"], r["value"]))
        if [a, b] != [float(design["SITES"][i][2]) for i in ctx[1:]] or (a - 1) * (
            b - 1
        ) >= 0:
            raise ValueError("Inconsistent source/donor")
        flip = (a - 1) * (y - 1) < 0
        if (
            int(r["valid"]) != 1
            or flip != int(r["reversed"])
            or (y == b) != int(r["donor_match"])
        ):
            raise ValueError("Outcome mismatch")
        family = r["mode"].split("_")[0]
        if family == "random" and abs(float(r["norm_fraction"]) - 1) > 1e-4:
            raise ValueError("Random control length mismatch")
        group = summary[family]
        group["n"] += 1
        group["reversals"] += int(flip)
        group["exact"] += int(y == b)
    if pending:
        raise ValueError("Missing conditions")
    return dict(summary)
