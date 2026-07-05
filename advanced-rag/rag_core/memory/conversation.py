"""Multi-turn conversation memory.

Per-session arrays of turns with a sliding window and TTL eviction: the window
preserves strict contextual integrity across long sessions (follow-ups resolve
against exactly what was said, in order) while bounding prompt growth; TTL
keeps abandoned sessions from leaking memory. Swap the in-process dict for
Redis behind the same interface when running multiple API replicas.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass(frozen=True)
class Turn:
    role: str  # "user" | "assistant"
    content: str
    timestamp: float


@dataclass
class _Session:
    turns: list[Turn] = field(default_factory=list)
    last_active: float = 0.0


class ConversationMemory:
    def __init__(
        self,
        *,
        max_turns: int = 20,
        ttl_seconds: int = 6 * 3600,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        self._now = now_fn
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def _evict_expired(self) -> None:
        now = self._now()
        expired = [
            sid
            for sid, session in self._sessions.items()
            if now - session.last_active > self.ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

    def append(self, session_id: str, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"unsupported role: {role!r}")
        now = self._now()
        with self._lock:
            self._evict_expired()
            session = self._sessions.setdefault(session_id, _Session())
            session.turns.append(Turn(role=role, content=content, timestamp=now))
            # Sliding window: keep only the most recent turns.
            if len(session.turns) > self.max_turns:
                session.turns = session.turns[-self.max_turns :]
            session.last_active = now

    def get_turns(self, session_id: str) -> list[Turn]:
        with self._lock:
            self._evict_expired()
            session = self._sessions.get(session_id)
            return list(session.turns) if session else []

    def get_messages(self, session_id: str) -> list[BaseMessage]:
        """History as LangChain messages, ready for a MessagesPlaceholder."""
        messages: list[BaseMessage] = []
        for turn in self.get_turns(session_id):
            if turn.role == "user":
                messages.append(HumanMessage(content=turn.content))
            else:
                messages.append(AIMessage(content=turn.content))
        return messages

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def active_sessions(self) -> int:
        with self._lock:
            self._evict_expired()
            return len(self._sessions)
