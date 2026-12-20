"""Recompute window ranks and cross-scores from rates and pressures."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_runs(file):
    runs = {}
    with Path(file).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            case = runs.setdefault(row["run"], {})
            day = float(row["day"])
            if day in case:
                raise ValueError("Duplicate run/date")
            case[day] = {
                k: float(row[k]) for k in ("oil", "water", "p_i1", "p_i2", "p_p1")
            }
            if not all(math.isfinite(x) for x in case[day].values()):
                raise ValueError("Non-finite observations")
    return runs


def wc(r):
    return 100 * r["water"] / (r["oil"] + r["water"])


def rmse(d):
    return math.sqrt(math.fsum(x * x for x in d) / len(d))


def score(trial, pressure, water):
    if trial.keys() != pressure.keys() or trial.keys() != water.keys():
        raise ValueError("Observation dates differ")
    dp, dw = [], []
    for day, row in sorted(trial.items()):
        fields = ("p_i1", "p_i2", "p_p1") if day < 20 else ("p_p1",)
        dp.extend(row[f] - pressure[day][f] for f in fields)
        if day >= 20:
            dw.append(wc(row) - wc(water[day]))
    if len(dp) != 44 or len(dw) != 8:
        raise ValueError("Expected 44 pressure and 8 water-cut observations")
    return [round(rmse(dw), 6), round(rmse(dp), 6)]


def edited_cells(answer):
    cells = set()
    for line in answer.split(" | "):
        a, b, c, d, prop, factor = line.split()
        if prop == "PERMX" and float(factor) != 1:
            cells.update(
                (i, j)
                for i in range(int(a), int(b) + 1)
                for j in range(int(c), int(d) + 1)
            )
    return cells


def analyze(file):
    runs = load_runs(file)
    labels = {r["run"] for r in records("reservoir/decks.csv")}
    if set(runs) != labels or len(labels) != 206:
        raise ValueError("Expected the 206 archived run labels")
    targets = json.loads((ROOT / "reservoir/targets.json").read_text(encoding="utf8"))

    def evaluate(run, target):
        p, w = targets[target]
        return score(runs[run], runs[p], runs[w])

    answers = {r["case"]: r["answer"] for r in records("results/proposals.csv")}
    overlap = sorted(edited_cells(answers["B"]) & edited_cells(answers["C"]))
    if overlap != [(4, 5), (5, 5), (6, 5)] or answers["A"] != "KEEP":
        raise ValueError("Unexpected proposals")
    matrix = {
        k: {
            label: evaluate(run, k)
            for label, run in [("initial", "initial")]
            + [(p, "proposal_" + p) for p in "BXC"]
        }
        for k in "BXC"
    }
    scans, ranks, good = [], {}, {}
    for target in "BC":
        base = matrix[target]["initial"]
        scores = {
            (i, j): evaluate(f"slide_{target}_{i:02}_{j}", target)
            for i in range(1, 12)
            for j in range(1, 10)
        }
        chosen = scores[overlap[0]]
        ranks[target] = [
            1 + sum(v[n] < chosen[n] for v in scores.values()) for n in (0, 1)
        ]
        good[target] = [
            k for k, v in scores.items() if all(x < y for x, y in zip(v, base))
        ]
        for (i, j), v in scores.items():
            scans.append(
                {
                    "target": target,
                    "column": i,
                    "row": j,
                    "wc_pp": v[0],
                    "pressure_bar": v[1],
                }
            )
    # Spatial tests use water cut alone. C and X share the same target curve.
    errors = {k: {j: evaluate(f"slide_B_04_{j}", k)[0] for j in (5, 6)} for k in "BC"}
    optimum = {k: min(v, key=v.get) for k, v in errors.items()}
    choices = {}
    for r in records("results/choices.csv"):
        choices[r["target"]] = {
            "oracle": optimum[r["target"]],
            "answer": int(r["answer"]),
            "candidate_rows": [int(r["first_row"]), int(r["second_row"])],
            "status": r["status"],
        }
    return {
        "labels": len(runs),
        "overlap": overlap,
        "ranks": ranks,
        "dual_improvement": good,
        "spatial_errors": errors,
        "choices": choices,
        "wc_day200": {
            k: round(wc(runs[k][200]), 6)
            for k in ("initial", "slide_B_04_5", "slide_B_04_6")
        },
        "matrix_wc_pp_bhp_bar": matrix,
        "X_isolated": {k: evaluate("split_X_" + k, "X") for k in ("010", "100")},
    }, scans
