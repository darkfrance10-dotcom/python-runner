"""Deterministic replay from recorded raw files (Stage 10 backtests).

Contract: replaying a file yields EXACTLY the recorded events, in recorded
order, with recorded exchange timestamps — no wall-clock dependence, no
reordering, no filling of gaps. If the recording has a gap (feed down, see
``stream.py``), the replay has the same gap: a backtest on a replay is a
backtest on what the live engine actually saw, not on a cleaned-up fiction.

Usage:
    for ev in replay_files(["state/predator/raw/20261128.jsonl"]):
        engine.on_event(ev)   # same code path as live
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

from data.types import event_from_json


def replay_files(paths: Iterable) -> Iterator:
    """Yield typed events from JSONL files, in path order then line order."""
    for p in paths:
        with open(p, "rt") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield event_from_json(line)


def replay_dir(root, day: str | None = None) -> Iterator:
    """Replay every raw file under ``root`` (optionally one UTC day)."""
    root = Path(root)
    pattern = f"{day}.jsonl*" if day else "*.jsonl*"
    yield from replay_files(sorted(root.glob(pattern)))


class Replay:
    """A recorded session: iterable, countable, re-iterable from disk."""

    def __init__(self, paths):
        self.paths = [Path(p) for p in paths]

    def __iter__(self) -> Iterator:
        yield from replay_files(self.paths)

    def count(self) -> int:
        return sum(1 for _ in self)
