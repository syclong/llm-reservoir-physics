"""Run OPM Flow on reconstructed cases or read existing ESMRY files."""

import argparse
import csv
import os
import struct
import subprocess
from pathlib import Path

import numpy as np

from reservoir.score import records

DAYS = np.array(
    [
        10,
        10.02,
        10.10,
        10.50,
        11,
        11.10,
        15,
        15.02,
        15.10,
        15.50,
        16,
        16.10,
        20,
        50,
        100,
        150,
        200,
        300,
        400,
        500,
    ]
)
FIELDS = [
    "WBHP:I1",
    "WBHP:I2",
    "WBHP:P1",
    "WOPR:P1",
    "WWPR:P1",
    "WWIR:I1",
    "WWIR:I2",
    "WWCT:P1",
]


def read_summary(path: Path) -> dict[str, np.ndarray]:
    """Join OPM 2026.04 ESMRY blocks at Fortran record boundaries."""
    with path.open("rb") as f:

        def block():
            head = f.read(4)
            if not head:
                return None
            n = struct.unpack(">I", head)[0]
            content = f.read(n)
            if len(content) != n or f.read(4) != head:
                raise ValueError("Incomplete ESMRY record")
            return content

        records = {}
        while (header := block()) is not None:
            name, count, typ = struct.unpack(">8si4s", header)
            dtype = np.dtype(
                f"S{int(typ[1:])}"
                if typ.startswith(b"C0")
                else {b"INTE": ">i4", b"REAL": ">f4", b"DOUB": ">f8", b"CHAR": "S8"}[
                    typ
                ]
            )
            data = bytearray()
            while len(data) < count * dtype.itemsize:
                chunk = block()
                if not chunk:
                    raise ValueError("Truncated ESMRY array")
                data.extend(chunk)
            records[name.decode().strip()] = np.frombuffer(
                data, dtype=dtype, count=count
            )
    return {
        k.decode().strip(): records[f"V{i}"].astype(float)
        for i, k in enumerate(records["KEYCHECK"])
    }


def series(path):
    s = read_summary(path)
    points = []
    for d in DAYS:
        choices = np.flatnonzero(np.isclose(s["TIME"], d, atol=0.0004, rtol=0))
        if len(choices) != 1:
            raise ValueError(f"Unexpected report indices for day {d}: {choices}")
        v = {k: float(s[k][choices[0]]) for k in FIELDS}
        if not all(np.isfinite(t) for t in v.values()):
            raise ValueError("Non-finite simulation value")
        q = v["WOPR:P1"] + v["WWPR:P1"]
        points.append(
            dict(day=float(d), **v, liquid=q, wc=100 * v["WWPR:P1"] / q if q else None)
        )
    return points


def audit(pts):
    errors = []
    for r in pts:
        d = r["day"]
        expected = [140 if 10 < d <= 11 else 100, 140 if 15 < d <= 16 else 100, 200]
        rates = [r["WWIR:I1"], r["WWIR:I2"], r["liquid"]]
        errors.append(max(abs(x - y) for x, y in zip(expected, rates)))
    return max(errors)


def run(bundle, output, reuse=False, executable="flow"):
    """Reuse identical inputs by hash and default to a fresh run directory."""
    import hashlib

    if output.exists():
        raise FileExistsError(output)
    if not reuse and any(bundle.glob("*/RUN.ESMRY")):
        raise FileExistsError("Choose a fresh opm/ directory or use --reuse")
    cache = {}
    rows = []
    keys = ["WBHP:I1", "WBHP:I2", "WBHP:P1", "WWIR:I1", "WWIR:I2", "WOPR:P1", "WWPR:P1"]
    for entry in records("reservoir/decks.csv"):
        name = entry["run"]
        folder = bundle / name
        for fn, field in [("RUN.DATA", "deck_sha256"), ("KZ.INC", "kz_sha256")]:
            if hashlib.sha256((folder / fn).read_bytes()).hexdigest() != entry[field]:
                raise ValueError(f"Mismatch: {name}/{fn}")
        pair = (entry["deck_sha256"], entry["kz_sha256"])
        if pair not in cache:
            if not reuse:
                with (folder / "run.log").open("xb") as log:
                    subprocess.run(
                        [executable, "RUN.DATA", "--solver-max-time-step-in-days=0.5"],
                        cwd=folder,
                        check=True,
                        env=dict(os.environ, OMP_NUM_THREADS="1"),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
            points = series(folder / "RUN.ESMRY")
            if audit(points) > 0.05:
                raise ValueError(f"Rate tolerance exceeded: {name}")
            cache[pair] = points
        for r in cache[pair]:
            rows.append([name, r["day"], *[r[k] for k in keys]])
    with output.open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["run", "day", "p_i1", "p_i2", "p_p1", "q_i1", "q_i2", "oil", "water"]
        )
        w.writerows(rows)
    print(len(cache), "distinct decks,", len(rows), "observations")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("opm_dir", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--reuse", action="store_true", help="Read existing RUN.ESMRY in each case"
    )
    ap.add_argument("--flow", default="flow")
    args = ap.parse_args()
    run(args.opm_dir, args.output, args.reuse, args.flow)
