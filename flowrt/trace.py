"""Session-level tracing: one trace that follows the whole interaction.

A per-run trace can report success even when the conversation drifts: one
turn answers a slightly different question and later turns build on that
answer without raising an exception. A session-level trace keeps routing
decisions, handlers, tool calls and replies in order across turns, so it shows
whether the interaction progressed correctly, not merely whether each graph
run completed.

Finalisation is deferred by default: the batch for a session stays open across
turns and is exported when the session ends. A deferred trace must eventually
close, otherwise the batch may never export, so the application needs a
finalisation path for explicit exits, timeouts, dropped connections and
abandoned sessions. ``finalize`` and ``finalize_idle`` are those paths.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class Span:
    kind: str
    """``turn``, ``route``, ``handler``, ``tool`` or ``reply``."""

    name: str
    turn: int
    started_at: float
    ended_at: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.time()
        return (end - self.started_at) * 1000.0

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "turn": self.turn,
                "started_at": self.started_at, "ended_at": self.ended_at,
                "attributes": self.attributes}


@dataclass
class SessionTrace:
    session_id: str
    spans: List[Span] = field(default_factory=list)
    opened_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    finalized: bool = False
    turn: int = 0

    def add(self, kind: str, name: str, **attributes: Any) -> Span:
        span = Span(kind=kind, name=name, turn=self.turn, started_at=time.time(), attributes=attributes)
        self.spans.append(span)
        self.last_activity = span.started_at
        return span

    def turns(self) -> List[List[Span]]:
        grouped: Dict[int, List[Span]] = {}
        for span in self.spans:
            grouped.setdefault(span.turn, []).append(span)
        return [grouped[k] for k in sorted(grouped)]

    def summary(self) -> str:
        lines = [f"session {self.session_id}: {self.turn} turn(s), {len(self.spans)} span(s), "
                 f"{'finalized' if self.finalized else 'open'}"]
        for span in self.spans:
            detail = ", ".join(f"{k}={v!r}" for k, v in span.attributes.items() if k != "message")
            lines.append(f"  t{span.turn} {span.kind:<8} {span.name:<24} {detail}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {"session_id": self.session_id, "opened_at": self.opened_at, "turns": self.turn,
                "finalized": self.finalized, "spans": [s.to_dict() for s in self.spans]}


class SessionTracer:
    """Keeps one open trace per session and exports it when the session ends."""

    def __init__(self, export_path: Optional[Path] = None, defer_finalization: bool = True) -> None:
        self.export_path = Path(export_path) if export_path else None
        self.defer_finalization = defer_finalization
        self.open: Dict[str, SessionTrace] = {}
        self.exported: List[SessionTrace] = []

    def trace_for(self, session_id: str) -> SessionTrace:
        trace = self.open.get(session_id)
        if trace is None or trace.finalized:
            trace = SessionTrace(session_id=session_id)
            self.open[session_id] = trace
        return trace

    @contextmanager
    def turn(self, session_id: str, message: str) -> Iterator[SessionTrace]:
        trace = self.trace_for(session_id)
        trace.turn += 1
        span = trace.add("turn", f"turn-{trace.turn}", message=message)
        try:
            yield trace
        finally:
            span.ended_at = time.time()
            if not self.defer_finalization:
                self.finalize(session_id)

    @contextmanager
    def span(self, trace: SessionTrace, kind: str, name: str, **attributes: Any) -> Iterator[Span]:
        span = trace.add(kind, name, **attributes)
        try:
            yield span
        finally:
            span.ended_at = time.time()

    def finalize(self, session_id: str) -> Optional[SessionTrace]:
        """Close and export a session's trace. Safe to call twice."""
        trace = self.open.pop(session_id, None)
        if trace is None:
            return None
        trace.finalized = True
        self.exported.append(trace)
        if self.export_path is not None:
            self.export_path.parent.mkdir(parents=True, exist_ok=True)
            with self.export_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(trace.to_dict()) + "\n")
        return trace

    def finalize_idle(self, idle_seconds: float, now: Optional[float] = None) -> List[SessionTrace]:
        """Close every open trace with no activity for ``idle_seconds`` (abandoned sessions)."""
        now = time.time() if now is None else now
        stale = [sid for sid, trace in self.open.items() if now - trace.last_activity >= idle_seconds]
        return [t for t in (self.finalize(sid) for sid in stale) if t is not None]

    def finalize_all(self) -> List[SessionTrace]:
        return [t for t in (self.finalize(sid) for sid in list(self.open)) if t is not None]
