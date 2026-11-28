"""Raw event persistence: append-only JSONL under ``state/predator/raw/``.

Decisions (recorded for Stage 10):
- Plain JSONL, NOT gzip: replay must be cheap to scan and grep; compression
  can be added later if volume demands it (audit F-17: full-rate raw is
  ~2-3 GB/day — decimation, not format, is the answer; the feed only
  records what the engine actually consumes).
- One file per UTC day, rotated by size (default 256 MB): ``YYYYMMDD.jsonl``,
  then ``YYYYMMDD.001.jsonl`` ... Rotation keeps single files manageable.
- fsync every N writes (default 500) + on close; a crash loses at most N
  events, and the loss is visible as a sequence gap on replay (never
  silently papered over).
- Raw ticks NEVER belong in git: ``state/predator/raw/`` is gitignored.
  Learned state (``state/predator/state.db``) IS committed back by the
  relay chain — raw market data is not.
- ``write()`` never raises into the caller: I/O errors are counted and
  logged, the engine keeps running.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from data.types import event_to_json

log = logging.getLogger("predator.data.store")

DEFAULT_MAX_BYTES = 256 * 1024 * 1024


def repo_root() -> Path:
    """Repo root = parent of ``predator/`` (this file lives in predator/data/)."""
    return Path(__file__).resolve().parents[2]


class RawStore:
    def __init__(self, root=None, max_bytes: int = DEFAULT_MAX_BYTES,
                 fsync_every: int = 500):
        if root is None:
            root = repo_root() / "state" / "predator" / "raw"
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.fsync_every = fsync_every
        self._f = None
        self._day = None
        self._part = 0
        self._bytes = 0  # bytes written to the current file (buffer-aware)
        self.written = 0
        self.dropped = 0
        self._since_fsync = 0

    # ------------------------------------------------------------ internals
    def _path(self) -> Path:
        suffix = "" if self._part == 0 else f".{self._part:03d}"
        return self.root / f"{self._day}.jsonl{suffix}"

    def _open(self, day: str) -> None:
        self._day = day
        self._part = 0
        while self._path().exists() and self._path().stat().st_size >= self.max_bytes:
            self._part += 1
        self._f = open(self._path(), "at")
        self._bytes = self._path().stat().st_size

    def _rotate_if_needed(self, day: str) -> None:
        if self._f is None or day != self._day:
            self.close()
            self._open(day)
        elif self._bytes >= self.max_bytes:
            # Rotation uses the in-memory byte count: the OS file size lags
            # behind the write buffer, so stat() would never trigger it.
            self.close()
            self._part += 1
            self._f = open(self._path(), "at")
            self._bytes = 0

    # ------------------------------------------------------------------ API
    def write(self, ev) -> bool:
        """Append one typed event (or a plain dict with a "type" tag).

        Returns False (and counts a drop) instead of raising on I/O errors.
        """
        try:
            line = event_to_json(ev) if not isinstance(ev, dict) else json.dumps(ev, separators=(",", ":"))
            ts = ev.ts if not isinstance(ev, dict) else ev.get("ts", 0)
            day = time.strftime("%Y%m%d", time.gmtime(ts or time.time()))
            self._rotate_if_needed(day)
            self._f.write(line + "\n")
            self.written += 1
            self._bytes += len(line) + 1
            self._since_fsync += 1
            if self._since_fsync >= self.fsync_every:
                self._f.flush()
                os.fsync(self._f.fileno())
                self._since_fsync = 0
            return True
        except (OSError, ValueError, TypeError, AttributeError) as e:
            self.dropped += 1
            log.warning("raw store write failed (%s); event dropped (%d total)",
                        e, self.dropped)
            return False

    def flush(self) -> None:
        if self._f:
            self._f.flush()
            try:
                os.fsync(self._f.fileno())
            except OSError:
                pass
            self._since_fsync = 0

    def close(self) -> None:
        if self._f:
            try:
                self.flush()
            finally:
                self._f.close()
                self._f = None

    def list_files(self) -> list[Path]:
        return sorted(self.root.glob("*.jsonl*"))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
