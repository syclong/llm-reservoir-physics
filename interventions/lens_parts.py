"""Separate intervention vectors and verify norms after BF16 rounding."""

from __future__ import annotations

import numpy as np


def rounded(x):
    """Round to nearest even in BF16 and return float64 for measurement."""
    x = np.asarray(x, dtype=np.float32)
    assert np.isfinite(x).all()
    u = x.view(np.uint32)
    return (
        ((u + np.uint32(32767) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000))
        .view(np.float32)
        .astype(float)
    )


def normalize(d):
    size = np.linalg.norm(d)
    if not size > 1e-12:
        raise ArithmeticError("Direction has zero or negligible norm")
    return d / size


def write_length(base, d, length):
    """Search along a fixed direction for the closest attainable norm."""
    if not length > 0:
        return base.copy()
    u = normalize(d)
    lo = 0.0
    hi = 2.0 * length
    r = length
    best = base
    err = length
    for _ in range(20):
        y = rounded(base + r * u)
        size = np.linalg.norm(y - base)
        if abs(size - length) < err:
            best, err = y, abs(size - length)
        if size < length:
            lo = r
            if r >= hi:
                hi *= 2
        else:
            hi = r
        r = (hi + lo) / 2
    return best


def project(rows, d):
    """Project onto the span of the readout vectors using an orthogonal basis."""
    if len(rows) == 0:
        return np.zeros_like(d)
    assert np.linalg.matrix_rank(rows) == len(rows)
    q, _ = np.linalg.qr(rows.T, mode="reduced")
    return q @ (q.T @ d)


def split(J, d, component):
    """Check projection accuracy and orthogonality of the residual."""
    null = d - component
    ratio = np.linalg.norm(J @ null) / np.linalg.norm(J @ d)
    dot = abs(float(null @ component)) / (np.linalg.norm(d) ** 2)
    if ratio > 1e-7 or dot > 1e-7:
        raise ArithmeticError((ratio, dot))
    return null


def perturbations(origin, full, parts, seed):
    base_len = np.linalg.norm(full)
    yield "self", origin
    yield "full", rounded(origin + full)
    for name, q in parts.items():
        yield name, rounded(origin + q)
        if name not in ("visible", "null"):
            yield "no_" + name, rounded(origin + full - q)
    size = min(np.linalg.norm(parts[k]) for k in ("visible", "null"))
    for name in ("visible", "null"):
        yield "equal_" + name, write_length(origin, parts[name], size)
    for i in range(3):
        g = np.random.default_rng(seed + i).normal(size=len(origin))
        yield f"random_{i}", write_length(origin, g, base_len)
