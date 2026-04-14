from __future__ import annotations

from datetime import datetime, timedelta


class HeartbeatMonitor:
    """Track module heartbeat freshness."""

    def __init__(self, timeout_seconds: int = 10):
        self.timeout_seconds = timeout_seconds
        self.last_seen: dict[str, datetime] = {}

    def beat(self, module_name: str) -> None:
        self.last_seen[module_name] = datetime.now()

    def status(self, module_name: str) -> str:
        last = self.last_seen.get(module_name)
        if last is None:
            return "UNKNOWN"
        if datetime.now() - last > timedelta(seconds=self.timeout_seconds):
            return "TIMEOUT"
        return "NORMAL"
