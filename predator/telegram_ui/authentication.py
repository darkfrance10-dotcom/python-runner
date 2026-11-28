import json, secrets, time
from collections import deque


class Authenticator:
    def __init__(self, user_id: int, max_per_min: int = 20, audit_path: str = "logs/audit.jsonl"):
        self.user_id, self.max, self.audit_path = user_id, max_per_min, audit_path
        self.hits = deque()

    def is_authorized(self, uid) -> bool:
        return self.user_id != 0 and uid == self.user_id   # unset ID => nobody is authorized

    def rate_ok(self, now=None) -> bool:
        now = time.time() if now is None else now
        while self.hits and now - self.hits[0] > 60:
            self.hits.popleft()
        if len(self.hits) >= self.max:
            return False
        self.hits.append(now)
        return True

    def audit(self, uid, action, allowed, detail=""):
        try:
            with open(self.audit_path, "a") as f:
                f.write(json.dumps({"ts": time.time(), "uid": uid, "action": action, "allowed": allowed, "detail": detail}) + "\n")
        except OSError:
            pass


class Confirmations:
    """Dangerous commands need a second step with a short-lived one-time code."""
    def __init__(self, ttl=60):
        self.ttl, self._p = ttl, {}

    def request(self, action, now=None) -> str:
        code = secrets.token_hex(2).upper()
        self._p[code] = (action, (time.time() if now is None else now) + self.ttl)
        return code

    def confirm(self, code, now=None):
        item = self._p.pop(code.upper(), None)
        if not item or (time.time() if now is None else now) > item[1]:
            return None
        return item[0]
