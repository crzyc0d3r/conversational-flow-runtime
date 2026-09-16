"""Session state: what must survive between graph runs, and where it lives.

Three kinds of information have three different lifetimes, and the whole
point of a conversational runtime is to stop them sharing one:

1. **Run state** tracks the nodes and outputs completed during one execution.
   It disappears when that run finishes. It lives on the flow instance
   (:attr:`flowrt.flow.Flow.completed`), not here.
2. **Conversation history** is the messages exchanged during one session. It
   must persist across graph runs. It lives in :class:`ConversationState`.
3. **Memory** stores facts that may outlive a conversation and appear in later
   sessions. Its retention policy is different from both, and it is out of
   scope here; see the README.

Three kinds of data belong to the session rather than to one graph run: the
conversation history, domain data produced by earlier turns (a finding from
turn two must still be available at turn six), and one-time setup such as
permissions or loaded customer records. Execution progress is deliberately
absent from that list: carrying it forward is what makes an agent replay its
first answer.

Session storage is an application decision. In-process storage stops being
reliable once several workers handle requests, because consecutive turns can
land on different processes, so a file-backed store is provided alongside the
in-memory one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

S = TypeVar("S", bound="ConversationState")


@dataclass
class ConversationState:
    """The session: history, the last routing decision, and private records.

    Subclasses add the domain fields their handlers need (an order id, a
    customer tier). Everything here is JSON-serialisable by construction.
    """

    messages: List[Dict[str, str]] = field(default_factory=list)
    """The canonical, user-visible conversation: ``{"role", "content"}`` dicts."""

    last_route: Optional[str] = None
    """The route the last turn was sent down."""

    events: List[Dict[str, Any]] = field(default_factory=list)
    """Private, structured records of agent work. Never fed back to the model."""

    agent_threads: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    """Per-agent threads of intermediate results, for debugging."""

    turn: int = 0
    """How many turns this session has handled."""

    # -- history -------------------------------------------------------------

    def append_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def append_assistant_message(self, content: str) -> None:
        """Put a reply into the canonical history read by the next turn."""
        self.messages.append({"role": "assistant", "content": content})

    def append_agent_result(self, agent: str, content: Any, visibility: str = "private",
                            kind: str = "result") -> None:
        """Record intermediate agent work.

        ``visibility="private"`` (the default) keeps the record out of the
        conversation history: it goes to ``events`` and the agent's thread,
        where engineers can inspect it when a run fails, without making later
        turns process it again. ``visibility="public"`` also appends it to the
        history as an assistant message.
        """
        record = {"turn": self.turn, "agent": agent, "kind": kind, "content": content,
                  "visibility": visibility}
        self.events.append(record)
        self.agent_threads.setdefault(agent, []).append(record)
        if visibility == "public":
            self.append_assistant_message(str(content))

    def last_user_message(self) -> str:
        for message in reversed(self.messages):
            if message["role"] == "user":
                return message["content"]
        return ""

    def history(self, window: Optional[int] = None) -> List[Dict[str, str]]:
        """The visible exchange, optionally limited to the most recent messages.

        Excluding scratch work slows history growth but does not stop it; a
        long session still needs a policy such as this recent-turn window.
        """
        if window is None or window <= 0:
            return list(self.messages)
        return list(self.messages[-window:])

    def summarise_older(self, keep: int, summariser=None) -> None:
        """Compress every message before the last ``keep`` into one summary line.

        The summary belongs to conversation history (it is what the next turn
        reads); durable facts extracted for later sessions belong to memory.
        """
        if len(self.messages) <= keep:
            return
        older, recent = self.messages[:-keep], self.messages[-keep:]
        if summariser is None:
            summary = "Earlier in this conversation: " + " | ".join(
                f"{m['role']}: {m['content'][:60]}" for m in older)
        else:
            summary = summariser(older)
        self.messages = [{"role": "system", "content": summary}] + recent

    # -- serialisation -------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: Type[S], data: Dict[str, Any]) -> S:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def snapshot(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


class SessionStore:
    """Interface: where sessions live between turns."""

    def load(self, session_id: str, state_class: Type[S]) -> Optional[S]:
        raise NotImplementedError

    def save(self, session_id: str, state: ConversationState) -> None:
        raise NotImplementedError

    def delete(self, session_id: str) -> None:
        raise NotImplementedError

    def ids(self) -> List[str]:
        raise NotImplementedError


class InMemorySessionStore(SessionStore):
    """Fine for one process and for tests. Not shared across workers."""

    def __init__(self) -> None:
        self._sessions: Dict[str, str] = {}

    def load(self, session_id: str, state_class: Type[S]) -> Optional[S]:
        raw = self._sessions.get(session_id)
        return state_class.from_dict(json.loads(raw)) if raw is not None else None

    def save(self, session_id: str, state: ConversationState) -> None:
        self._sessions[session_id] = state.snapshot()

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def ids(self) -> List[str]:
        return sorted(self._sessions)


class JsonFileSessionStore(SessionStore):
    """One JSON file per session in a directory; survives process restarts."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in session_id)
        return self.directory / f"{safe}.json"

    def load(self, session_id: str, state_class: Type[S]) -> Optional[S]:
        path = self._path(session_id)
        if not path.is_file():
            return None
        return state_class.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def save(self, session_id: str, state: ConversationState) -> None:
        self._path(session_id).write_text(state.snapshot(), encoding="utf-8")

    def delete(self, session_id: str) -> None:
        path = self._path(session_id)
        if path.is_file():
            path.unlink()

    def ids(self) -> List[str]:
        return sorted(p.stem for p in self.directory.glob("*.json"))
