"""Reconstruct prompts and OPM cases offline from the upstream BASE.DATA."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_BLOB = "f5de8a84827ed456a476ab55afe3187eed067996"


def read(p):
    return p.read_text(encoding="utf-8-sig")


def records(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def sector(source):
    # Normalize line endings to LF before verifying the upstream Git blob ID.
    raw = read(source)
    b = raw.encode("utf-8")
    blob = hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
    if blob != SOURCE_BLOB:
        raise ValueError(f"Source revision mismatch: {blob}. Expected {SOURCE_BLOB}")
    arrays = {}
    for name in ("PORO", "PERMX", "PERMY", "PERMZ"):
        values = raw.split("\n" + name + "\n", 1)[1].split("/", 1)[0].split()
        if len(values) != 60 * 50:
            raise ValueError(f"Unexpected grid size for {name}")
        # I varies fastest. Select one-based columns 17-29 and rows 40-48.
        arrays[name] = "\n".join(
            " ".join(values[60 * j + 16 : 60 * j + 29]) for j in range(39, 48)
        )
    if arrays["PERMX"] != arrays["PERMY"]:
        raise ValueError("The horizontal components differ.")
    return arrays


def restore_deck(row, arrays):
    template = read(ROOT / "reservoir" / (row["template"] + ".in"))
    for key in ("PORO", "PERMX"):
        template = template.replace("@" + key + "@", arrays[key])
    if row["multiply"]:
        block = "MULTIPLY\n" + row["multiply"].replace("|", "\n") + "\n"
        template = template.replace("\nPROPS\n", "\n" + block + "PROPS\n")
    return template


def checked(content, expected, label):
    b = content.encode("utf-8")
    if hashlib.sha256(b).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return b


def build(source, destination=None):
    a = sector(source)
    kz = "PERMZ\n" + a["PERMZ"] + "\n/\n"
    bundle = {}
    for d in records("reservoir/decks.csv"):
        label = d["run"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", label):
            raise ValueError(label)
        bundle[f"opm/{label}/RUN.DATA"] = checked(
            restore_deck(d, a), d["deck_sha256"], label
        )
        bundle[f"opm/{label}/KZ.INC"] = checked(kz, d["kz_sha256"], label)
    base = bundle["opm/initial/RUN.DATA"].decode()
    cfg = json.loads(read(ROOT / "inference/config.json"))
    expected = {("edit", k) for k in "ABCX"} | {("spatial", k) for k in "BC"}
    for row in records("inference/prompts.csv"):
        task, case = row["task"], row["case"]
        if (task, case) not in expected:
            raise ValueError(f"Unexpected or repeated prompt: {task}/{case}")
        expected.remove((task, case))
        key = f"{task}/{case}"
        content = read(ROOT / row["template"]).replace("@DECK@\n", base)
        bundle[f"prompts/{key}.txt"] = checked(content, row["prompt_sha256"], key)
        rendered = cfg["prefix"] + content + cfg["suffix"]
        bundle[f"rendered/{key}.txt"] = checked(rendered, row["rendered_sha256"], key)
    if expected or len(bundle) != 2 * 206 + 2 * 6:
        raise ValueError("Incomplete replay manifest")
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=False)
        for name, payload in bundle.items():
            file = destination / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(payload)
    print(
        "Verified 206 deck labels and 6 prompts (4 editing, 2 spatial), including rendered text."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rebuild the study prompts and simulation inputs offline."
    )
    parser.add_argument("source", type=Path, help="Exact upstream BASE.DATA")
    parser.add_argument("--out", type=Path, help="Write to a NEW directory")
    args = parser.parse_args()
    build(args.source, args.out)
