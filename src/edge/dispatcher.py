from __future__ import annotations

from collections import deque

from src.edge.message_schema import TaskMessage


class Dispatcher:
    """In-memory task dispatcher used by the MVP."""

    def __init__(self):
        self.queue: deque[TaskMessage] = deque()

    def submit(self, message: TaskMessage) -> None:
        self.queue.append(message)

    def next_task(self) -> TaskMessage | None:
        return self.queue.popleft() if self.queue else None
