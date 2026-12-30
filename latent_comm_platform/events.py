# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .protocol import AgentMessage


Handler = Callable[[AgentMessage], Awaitable[None]]


@dataclass
class EventBus:
    """
    Minimal event-driven bus:
    - agents subscribe to receiver ids
    - orchestrator publishes messages
    """

    queue_max: int = 1000
    suppress_handler_errors: bool = False

    def __post_init__(self) -> None:
        self._q: asyncio.Queue[AgentMessage] = asyncio.Queue(maxsize=self.queue_max)
        self._subs: dict[str, list[Handler]] = {}
        self._running = False

    def subscribe(self, receiver: str, handler: Handler) -> None:
        self._subs.setdefault(receiver, []).append(handler)

    async def publish(self, msg: AgentMessage) -> None:
        await self._q.put(msg)

    async def run(self, *, stop_event: asyncio.Event) -> None:
        self._running = True
        while not stop_event.is_set():
            try:
                msg = await asyncio.wait_for(self._q.get(), timeout=0.2)
            except asyncio.TimeoutError:
                continue

            handlers = self._subs.get(msg.receiver, [])
            for h in handlers:
                try:
                    await h(msg)
                except Exception:
                    if not self.suppress_handler_errors:
                        raise
            self._q.task_done()
        self._running = False

    def stats(self) -> dict[str, Any]:
        return {"queued": int(self._q.qsize()), "subscribers": {k: len(v) for k, v in self._subs.items()}}

