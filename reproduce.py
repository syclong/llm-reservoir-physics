"""Recompute the three study tests with the Python standard library."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from interventions.score import analyze as swaps
from jlens.analyze import analyze as readouts
from reservoir.score import ROOT
from reservoir.score import analyze as physical


def verify():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")


def write_table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description="Audit the three archived SPE10 tests")
    cli.add_argument(
        "--out", type=Path, help="Write detailed tables to a new directory"
    )
    cli.add_argument("--flow", type=Path, default=ROOT / "results/flow.csv")
    args = cli.parse_args()
    verify()
    flow, scan = physical(args.flow)
    lens, profiles = readouts()
    result = {"physical": flow, "readouts": lens, "swaps": swaps()}
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(report, end="")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "audit.json").write_text(report, encoding="utf8")
        write_table(args.out / "windows.csv", scan)
        write_table(args.out / "profiles.csv", profiles)
        rows = [
            {"target": k, "plan": p, "wc_pp": w, "pressure_bar": h}
            for k, v in flow["matrix_wc_pp_bhp_bar"].items()
            for p, (w, h) in v.items()
        ]
        write_table(args.out / "cross_scores.csv", rows)


if __name__ == "__main__":
    main()
