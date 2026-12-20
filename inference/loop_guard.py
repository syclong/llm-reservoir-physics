"""Detect local loops without penalizing repetition during normal decoding."""

from __future__ import annotations

from dataclasses import dataclass


def exact_period(tokens, nxt):
    """Trigger only if the next token would extend a sustained exact cycle."""
    n = len(tokens)
    if n < 24:
        return 0
    if tokens[-24:] == [nxt] * 24:
        return 1
    if n < 96:
        return 0
    # Check the final tokens first, then compare the entire repeated sequence.
    for p in range(2, min(4096, n // 3) + 1):
        if (
            tokens[-p] != nxt
            or tokens[-1] != tokens[-1 - p]
            or tokens[-12:] != tokens[-12 - p : -p]
        ):
            continue
        size = max(96, 3 * p)
        if n >= size and tokens[-size:-p] == tokens[-size + p :]:
            return p
    return 0


def overlap(tokens, width=256, k=6):
    """Measure six-token overlap with prior text in nonoverlapping windows."""
    if len(tokens) < 2 * width:
        return 0.0
    recent = tokens[-width:]
    past = tokens[-(8192 + width) : -width]
    phrases = {tuple(past[i : i + k]) for i in range(len(past) - k + 1)}
    hits = sum(tuple(recent[i : i + k]) in phrases for i in range(width - k + 1))
    return hits / (width - k + 1)


@dataclass(frozen=True)
class Trigger:
    kind: str
    period: int
    coverage: float


class LoopGuard:
    def __init__(self):
        self.tokens = []
        self.alerts = []
        self.hits = 0
        self.coverage = 0.0
        self.armed_until = -1

    def observe(self, token):
        self.tokens.append(token)
        n = len(self.tokens)
        if n % 256 == 0:
            self.coverage = overlap(self.tokens)
            self.hits = self.hits + 1 if self.coverage >= 0.85 else 0
            if self.hits >= 3:
                self.armed_until = n + 192

    def trigger(self, top):
        n = len(self.tokens)
        period = exact_period(self.tokens, top)
        if period:
            return Trigger("exact", period, self.coverage)
        if n < self.armed_until:
            # Require a local repeat after three consecutive high-overlap windows.
            last = self.tokens[-8208:]
            phrase = last[-10:] + [top]
            if sum(last[i : i + 11] == phrase for i in range(len(last) - 10)) >= 2:
                return Trigger("near", 0, self.coverage)
        return None

    def intervene(self, ranked, blocked, end, signal):
        """Suppress confirmed loops and stop only after repeated intervention."""
        n = len(self.tokens)
        self.alerts = [i for i in self.alerts if n - i <= 1536] + [n]
        self.hits = 0
        self.armed_until = -1
        if len(self.alerts) >= 4:
            return end, "close_persistent_loop"
        history = self.tokens[-8192:]
        banned = {ranked[0]} | set(blocked)
        for k in (10, 6):
            tail = history[-k:]
            banned.update(
                history[i + k]
                for i in range(len(history) - k)
                if history[i : i + k] == tail
            )
        for t in ranked[1:]:
            if t not in banned:
                return t, "escape"
        # If necessary, reuse a prior nonspecial token to avoid premature closure.
        return next(
            t for t in ranked[1:] if t not in blocked and t != ranked[0]
        ), "escape_relaxed"


class SustainedGuard(LoopGuard):
    def __init__(self):
        super().__init__()
        self.repeated_blocks = 0

    def observe(self, token):
        super().observe(token)
        if len(self.tokens) % 256 == 0:
            self.repeated_blocks = (
                self.repeated_blocks + 1 if self.coverage >= 0.95 else 0
            )

    def intervene(self, ranked, blocked, end, signal):
        # The original detector must first confirm a repeating continuation.
        if self.repeated_blocks >= 18:
            return end, "close_sustained_loop"
        return super().intervene(ranked, blocked, end, signal)
