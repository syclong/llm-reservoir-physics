"""Load the Qwen4 BF16 text model from local files."""

import gc
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextConfig,
    Qwen4MoeTextRotaryEmbedding,
)

# On HIP, PyTorch uses the cublas enum to select AMD rocBLAS.
# Fix the batched matrix multiply backend to keep reduction order consistent.
if torch.version.hip:
    torch.backends.cuda.preferred_blas_library("cublas")
torch.use_deterministic_algorithms(True)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


MODEL = None
NGRAM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
GIB = 2**30
log = print


def configure(folder):
    global MODEL, mapping
    MODEL = Path(folder)
    mapping = read(MODEL / "model.safetensors.index.json")["weight_map"]


@dataclass(frozen=True)
class TensorFile:
    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: str


def read_headers():
    lookup = {}
    for filename in sorted(set(mapping.values())):
        if Path(filename).name != filename:
            raise ValueError("Invalid shard name")
        path = MODEL / filename
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if size <= 0 or size > 16 * 1024**2:
                raise ValueError(path)
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        for key, val in header.items():
            a, b = val["data_offsets"]
            if (
                key in lookup
                or mapping.get(key) != path.name
                or not 0 <= a <= b <= path.stat().st_size - size - 8
            ):
                raise ValueError(f"Invalid index or data range for {key}")
            shape = tuple(val["shape"])
            elem = {"BF16": 2, "I64": 8}[val["dtype"]]
            if b - a != int(np.prod(shape)) * elem:
                raise ValueError(key)
            lookup[key] = TensorFile(path, 8 + size + a, shape, val["dtype"])
    if lookup.keys() != mapping.keys():
        raise ValueError("Model index and shard headers disagree")
    return lookup


def copy_tensor(src: TensorFile, device):
    # Use one 64 MiB buffer to copy raw bytes into BF16 or int64 tensors.
    dtype = {"BF16": torch.bfloat16, "I64": torch.int64}[src.dtype]
    tensor = torch.empty(src.shape, device=device, dtype=dtype)
    flat = tensor.view(-1)
    length = min(flat.numel(), 64 * 1024 * 1024 // tensor.element_size())
    scratch = torch.empty(length, dtype=dtype) if tensor.is_cuda else None
    with src.path.open("rb", buffering=0) as f:
        f.seek(src.offset)
        for begin in range(0, flat.numel(), length):
            region = flat[begin : begin + length]
            host = scratch[: region.numel()] if scratch is not None else region
            view = memoryview(host.view(torch.uint8).numpy())
            while len(view):
                n = f.readinto(view)
                if not n:
                    raise EOFError(src.path)
                view = view[n:]
            if scratch is not None:
                region.copy_(host)
    return tensor


class ShardedLookup(nn.Module):
    """Read only requested rows to avoid a 38 GiB concatenation buffer."""

    def __init__(self, shards):
        super().__init__()
        self.register_buffer(
            "weight", torch.empty(0, dtype=torch.bfloat16), persistent=False
        )
        self.parts = [
            np.memmap(s.path, dtype="<u2", mode="r", offset=s.offset, shape=s.shape)
            for s in shards
        ]
        self.ends = np.cumsum([s.shape[0] for s in shards])
        self.width = shards[0].shape[1]
        if not all(s.dtype == "BF16" and s.shape[1] == self.width for s in shards):
            raise ValueError("Incompatible n-gram shards")

    def forward(self, ids):
        x = ids.detach().cpu().numpy().reshape(-1)
        if x.size and (x.min() < 0 or x.max() >= self.ends[-1]):
            raise IndexError("N-gram index out of range")
        which = np.searchsorted(self.ends, x, side="right")
        out = np.empty((x.size, self.width), dtype=np.uint16)
        for part in np.unique(which):
            mask = which == part
            base = 0 if not part else self.ends[part - 1]
            out[mask] = self.parts[part][x[mask] - base]
        return (
            torch.from_numpy(out)
            .view(torch.bfloat16)
            .reshape(*ids.shape, self.width)
            .to(ids.device)
        )


def to_cpu(module, args):
    return tuple(v.to("cpu") if torch.is_tensor(v) else v for v in args)


def to_gpu(module, args, result):
    return result.to("cuda:0")


def config_from_disk():
    config = read(MODEL / "config.json")["text_config"]
    config.update(
        attn_implementation="eager", experts_implementation="eager", use_kernels=False
    )
    return Qwen4MoeTextConfig(**config)


def source_name(key):
    if key.startswith("model."):
        return "model.language_model." + key[len("model.") :]
    return key


def on_cpu(name, cpu_experts):
    match = re.fullmatch(
        r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)", name
    )
    return bool(match and int(match[1]) >= 40 - cpu_experts)


def make_meta():
    config = config_from_disk()
    with torch.device("meta"):
        net = Qwen4MoeForCausalLM(config)
    return net.eval()


def check_layout(net, lookup, cpu_experts):
    table_key = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    counts = {"cpu": 0, "cuda:0": 0, "lookup": 0}
    active = set()
    for k, t in net.state_dict().items():
        src = source_name(k)
        if k == table_key:
            names = [
                f"{NGRAM}.shard_{i}.weight" for i in range(net.config.split_ngram_parts)
            ]
            shapes = [tuple(lookup[n]["shape"]) for n in names]
            if sum(s[0] for s in shapes) != t.shape[0] or not all(
                s[1] == t.shape[1] for s in shapes
            ):
                raise ValueError("Inconsistent n-gram dimensions")
            active.update(names)
            counts["lookup"] += t.numel() * 2
            continue
        desc = lookup[src]
        if tuple(desc["shape"]) != tuple(t.shape) or desc["dtype"] != (
            "I64" if t.dtype == torch.int64 else "BF16"
        ):
            raise ValueError(f"Weight shape or dtype mismatch for {k}")
        active.add(src)
        counts["cpu" if on_cpu(k, cpu_experts) else "cuda:0"] += t.numel() * (
            8 if t.dtype == torch.int64 else 2
        )
    other = [
        k
        for k in lookup
        if k not in active and not k.startswith(("model.visual.", "mtp."))
    ]
    if other:
        raise ValueError(f"Unmatched text weights: {other[:5]}")
    return {k: round(v / GIB, 4) for k, v in counts.items()}


def load_text(cpu_experts=8):
    import psutil

    if not 0 <= cpu_experts <= 40:
        raise ValueError("cpu_experts must be between 0 and 40 inclusive")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA or ROCm GPU is required")
    headers = read_headers()
    net = make_meta()
    plan = check_layout(net, {k: vars(v) for k, v in headers.items()}, cpu_experts)
    if psutil.virtual_memory().available / GIB < plan["cpu"] + 8:
        raise RuntimeError("Insufficient host memory to leave 8 GiB free")
    log("text BF16 allocation GiB", plan)
    parts = [
        headers[f"{NGRAM}.shard_{i}.weight"]
        for i in range(net.config.split_ngram_parts)
    ]
    net.model.layers[1].ple.ple_embedding.ngram_embedding = ShardedLookup(parts)
    # Recreate nonpersistent RoPE buffers in FP32 from the model configuration.
    net.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(net.config).to("cuda:0")
    began = time.monotonic()
    params = dict(net.named_parameters())
    keys = net.state_dict()
    for ix, k in enumerate(
        sorted(
            keys,
            key=lambda x: (
                headers[source_name(x)].path.name,
                headers[source_name(x)].offset,
            ),
        )
    ):
        desc = headers[source_name(k)]
        parent, _, field = k.rpartition(".")
        obj = net.get_submodule(parent)
        dest = "cpu" if on_cpu(k, cpu_experts) else "cuda:0"
        val = copy_tensor(desc, dest)
        setattr(
            obj, field, nn.Parameter(val, requires_grad=False) if k in params else val
        )
        if ix % 80 == 0:
            log(
                "loaded tensors",
                ix + 1,
                "/",
                len(keys),
                "GPU GiB",
                round(torch.cuda.memory_allocated() / GIB, 2),
            )
    for layer in net.model.layers[40 - cpu_experts :]:
        layer.mlp.experts.register_forward_pre_hook(to_cpu)
        layer.mlp.experts.register_forward_hook(to_gpu)
    if any(t.is_meta for t in [*net.parameters(), *net.buffers()]):
        raise ValueError("Some model tensors are still on the meta device")
    if not all(p.dtype == torch.bfloat16 for p in net.parameters()):
        raise ValueError("Expected all parameters to use BF16")
    gc.collect()
    torch.cuda.synchronize()
    log(
        "weights ready in",
        round(time.monotonic() - began, 1),
        "s; GPU GiB",
        round(torch.cuda.memory_allocated() / GIB, 2),
    )
    return net.eval()


def tokenizer():
    return Tokenizer.from_file(str(MODEL / "tokenizer-compat/tokenizer.json"))
