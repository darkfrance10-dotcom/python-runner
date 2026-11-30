"""Raw-event recorder / deterministic replayer (JSON lines, optionally gzip)."""
from __future__ import annotations
import gzip, json, os


def _open(path, mode):
    return gzip.open(path, mode + "t") if str(path).endswith(".gz") else open(path, mode)


class Recorder:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = _open(path, "a"); self.n = 0

    def write(self, ev):
        self.f.write(json.dumps(ev, separators=(",", ":")) + "\n"); self.n += 1
        if self.n % 500 == 0: self.f.flush()

    def close(self):
        try: self.f.close()
        except Exception: pass


def replay(path):
    with _open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line: yield json.loads(line)


def merge_sorted(*streams):
    """Deterministic merge of already time-ordered streams (stable on ties)."""
    import heapq
    def keyed(i, s):
        for n, ev in enumerate(s): yield (ev["ts"], i, n, ev)
    for _, _, _, ev in heapq.merge(*[keyed(i, s) for i, s in enumerate(streams)], key=lambda x: x[:3]):
        yield ev
