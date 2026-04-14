from __future__ import annotations


class RetryManager:
    """Minimal retry policy holder for edge execution tasks."""

    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        self.retry_count: dict[str, int] = {}

    def should_retry(self, task_id: str) -> bool:
        current = self.retry_count.get(task_id, 0)
        if current >= self.max_retries:
            return False
        self.retry_count[task_id] = current + 1
        return True
