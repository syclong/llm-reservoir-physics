"""Run BF16 inference using local weights and reconstructed prompts."""

import argparse
import hashlib
import json
from pathlib import Path

from inference.loop_guard import LoopGuard, SustainedGuard
from reservoir.score import ROOT, records

CONFIG = json.loads((ROOT / "inference/config.json").read_text(encoding="utf8"))
EOS = {248044, 248046}


def prompt(folder, case, task="edit"):
    entries = {(r["task"], r["case"]): r for r in records("inference/prompts.csv")}
    if (task, case) not in entries:
        raise ValueError(f"No such study prompt: {task}/{case}")
    entry = entries[task, case]
    raw = (folder / "rendered" / task / f"{case}.txt").read_text(encoding="utf8")
    if hashlib.sha256(raw.encode()).hexdigest() != entry["rendered_sha256"]:
        raise ValueError("Prompt mismatch")
    return raw


def options():
    cli = argparse.ArgumentParser(
        description="Run the open-weight model on one reconstructed prompt."
    )
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--lens", required=True, type=Path)
    cli.add_argument("--bundle", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path, help="New output directory")
    cli.add_argument("--cpu-experts", type=int, default=8)
    return cli


def load(args):
    import torch

    from inference import loader

    if loader.sha(args.lens) != CONFIG["lens_sha256"]:
        raise ValueError("Use the English lens version in inference/config.json")
    loader.configure(args.model)
    tok = loader.tokenizer()
    for name, pair in CONFIG["fields"].items():
        ids = [
            tok.encode(s if name == "row" else " " + s, add_special_tokens=False).ids
            for s in pair
        ]
        if ids != [[i] for i in CONFIG["pairs"][name]]:
            raise ValueError(f"Tokenizer mismatch for {name}")
    matrix = torch.load(args.lens, map_location="cpu", weights_only=True)["J"]
    if any(tuple(matrix[i].shape) != (2048, 8192) for i in range(40)):
        raise ValueError("Lens dimensions differ")
    torch.set_grad_enabled(False)
    torch.set_num_threads(6)
    return loader.load_text(args.cpu_experts), tok, matrix


def step(model, ids, cache=None):
    import torch

    x = torch.tensor([ids], device="cuda:0")
    state = model.model(input_ids=x, cache=cache, use_cache=True)
    scores = model.lm_head(state.last_hidden_state[0, -1]).float().cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite model output")
    return scores, state.cache


def probes(model, matrix, pairs):
    import torch

    head = model.lm_head.weight
    # Project token-pair weight differences before predicting the next token.
    diff = torch.stack([(head[i].float() - head[j].float()).cpu() for i, j in pairs])
    return torch.stack([diff @ matrix[i].float() for i in range(40)]).to("cuda:0")


def generate(args):
    from contextlib import ExitStack

    raw = prompt(args.bundle, args.case, args.task)
    model, tok, matrix = load(args)
    import torch

    tokens = tok.encode(raw, add_special_tokens=False).ids
    limit = model.config.max_position_embeddings - len(tokens)
    if args.max_tokens is not None:
        limit = min(limit, args.max_tokens)
    if limit <= 0:
        raise ValueError("Empty generation window")
    end = tok.token_to_id("</think>")
    blocked = EOS | {end, tok.token_to_id("<think>"), tok.token_to_id("<|im_start|>")}
    spatial = args.task == "spatial"
    guard = SustainedGuard() if spatial and args.case == "B" else LoopGuard()
    final = LoopGuard()
    names = list(CONFIG["pairs"])[: 10 if spatial else 8]
    proj = probes(model, matrix, [CONFIG["pairs"][k] for k in names])
    del matrix
    last = torch.empty((40, 8192), device="cuda:0", dtype=torch.bfloat16)

    def record(i):
        def hook(_, inputs, h):
            last[i].copy_((h[0] if isinstance(h, tuple) else h)[0, -1])

        return hook

    args.out.mkdir(parents=True, exist_ok=False)
    cache, closed, forced = None, False, False
    stop = "budget"
    with ExitStack() as stack:
        data = stack.enter_context((args.out / "scores.f32").open("wb"))
        log = stack.enter_context(
            (args.out / "tokens.jsonl").open("w", encoding="utf8")
        )
        for i, block in enumerate(model.model.layers):
            stack.callback(block.register_forward_hook(record(i)).remove)
        for t in range(limit):
            z, cache = step(model, tokens, cache)
            score = torch.bmm(proj, last.float().unsqueeze(-1)).squeeze(-1)
            data.write(score.cpu().numpy().astype("<f4", copy=False).tobytes())
            top = pick = int(z.argmax())
            operation = None
            if top not in EOS and (closed or top != end):
                trig = (final if closed else guard).trigger(top)
                if trig and closed:
                    stop = "answer_loop"
                    operation = stop
                elif trig:
                    ranked = [top] + [
                        i for i in z.topk(128).indices.tolist() if i != top
                    ]
                    pick, operation = guard.intervene(ranked, blocked, end, trig)
            print(
                json.dumps({"index": t, "id": pick, "operation": operation}), file=log
            )
            if operation == "answer_loop":
                break
            if pick in EOS:
                stop = "eos" if closed else "no_answer"
                break
            if not closed and pick == end:
                closed, forced = True, bool(operation)
            else:
                (final if closed else guard).observe(pick)
            tokens = [pick]
    result = {
        "task": args.task,
        "case": args.case,
        "stop": stop,
        "forced_end": forced,
        "fields": names,
        "shape": [t + 1, 40, len(names)],
        "answer": tok.decode(final.tokens, skip_special_tokens=False),
    }
    (args.out / "answer.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = options()
    parser.add_argument("--task", choices=["edit", "spatial"], default="edit")
    parser.add_argument("--case", required=True, choices=list("ABCX"))
    parser.add_argument("--max-tokens", type=int, help="Optional smoke test cap")
    args = parser.parse_args()
    if args.task == "spatial" and args.case not in {"B", "C"}:
        parser.error("Test 2 uses only water-cut targets B and C.")
    generate(args)
