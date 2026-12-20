"""Patch a single site across opposing edits with verified prefixes."""

import csv
import hashlib
import json
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from inference.generate import load, options, prompt, step
from interventions.lens_parts import project, rounded, write_length
from reservoir.score import ROOT

DESIGN = json.loads((ROOT / "interventions/design.json").read_text(encoding="utf8"))


def prefixes(runs):
    for n, (case, t, _) in enumerate(DESIGN["SITES"]):
        with (runs / case / "tokens.jsonl").open(encoding="utf8") as f:
            ids = [json.loads(next(f))["id"] for _ in range(t + 2)]
        digest = hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()
        if digest != DESIGN["prefix_sha256"][n] or ids[-2:] != [28463, 220]:
            raise ValueError(
                f"Site {n} differs from the recorded prefix; do not reuse offsets."
            )
        yield case, ids[:-2]


def decode(model, tok, cache, layer=None, replacement=None):
    import copy

    import torch

    used = []

    def hook(_, inputs, h):
        out = h[0] if isinstance(h, tuple) else h
        if out.shape != (1, 1, 8192) or used:
            raise ValueError("Unexpected state shape or hook count")
        used.append(True)
        v = torch.as_tensor(replacement, device=out.device, dtype=out.dtype).view_as(
            out
        )
        return (v, *h[1:]) if isinstance(h, tuple) else v

    c = copy.deepcopy(cache)
    with ExitStack() as stack:
        if layer is not None:
            stack.callback(model.model.layers[layer].register_forward_hook(hook).remove)
        _, c = step(model, [28463], c)
    if len(used) != int(layer is not None):
        raise ValueError("Missing intervention")
    z, c = step(model, [220], c)
    generated = []
    for _ in range(10):
        token = int(z.argmax())
        if token not in (*range(15, 25), 13):
            break
        generated.append(token)
        z, c = step(model, [token], c)
    text = tok.decode(generated, skip_special_tokens=False)
    if len(generated) >= 10 or not re.fullmatch(r"\d+(?:\.\d+)?\.?", text):
        raise ValueError(f"Non-numeric output: {text!r}")
    return float(text.rstrip("."))


def variants(states, J, heads, layer, i, j):
    # Project the same state difference onto the row space and word-pair span.
    origin = states[i]
    d = states[j] - origin
    try:
        visible = np.linalg.solve(J @ J.T, J @ d) @ J
    except np.linalg.LinAlgError:
        visible = np.linalg.lstsq(J.T, d, rcond=1e-12)[0] @ J
    yield "full", states[j]
    yield "visible", rounded(origin + visible)
    yield "physics", rounded(origin + project(heads @ J, d))
    seed = DESIGN["SEED"] + layer * 1000 + i * 100 + j * 10
    for k in range(3):
        v = np.random.default_rng(seed + k).normal(size=len(d))
        yield f"random_{k}", write_length(origin, v, np.linalg.norm(d))


def replay(args):
    from collections import defaultdict

    sites = list(prefixes(args.runs))
    model, tok, mat = load(args)
    states = defaultdict(list)

    def capture(layer):
        def hook(_, inputs, h):
            v = h[0] if isinstance(h, tuple) else h
            states[layer].append(v[0, -1].cpu().double().numpy().copy())

        return hook

    def load_cache(n):
        case, ids = sites[n]
        text = prompt(args.bundle, case)
        _, c = step(model, tok.encode(text, add_special_tokens=False).ids)
        for token in ids:
            _, c = step(model, [token], c)
        return c

    for n in range(len(sites)):
        cache = load_cache(n)
        if decode(model, tok, cache) != float(DESIGN["SITES"][n][2]):
            raise ValueError(f"Clean value mismatch at {n}")
        with ExitStack() as stack:
            for layer in DESIGN["LAYERS"]:
                stack.callback(
                    model.model.layers[layer]
                    .register_forward_hook(capture(layer))
                    .remove
                )
            step(model, [28463], cache)
        del cache

    def token(word):
        ids = tok.encode(" " + word, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(word)
        return ids[0]

    head = model.lm_head.weight
    heads = np.stack(
        [
            (head[token(a)].float() - head[token(b)].float()).cpu().double().numpy()
            for a, b in DESIGN["physics_pairs"]
        ]
    )
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "predictions.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "source", "donor", "mode", "value"])
        for n in range(len(sites)):
            cache = load_cache(n)
            for i, j in DESIGN["PAIRS"]:
                if i != n:
                    continue
                for layer in DESIGN["LAYERS"]:
                    J = mat[layer].cpu().double().numpy()
                    for mode, v in variants(states[layer], J, heads, layer, i, j):
                        writer.writerow(
                            [layer, i, j, mode, decode(model, tok, cache, layer, v)]
                        )
                        f.flush()
            del cache


if __name__ == "__main__":
    cli = options()
    cli.add_argument(
        "--runs", required=True, type=Path, help="Directory with B/ and C/ local runs"
    )
    replay(cli.parse_args())
