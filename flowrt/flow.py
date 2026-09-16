"""A small task-graph engine with the same lifecycle as a one-shot agent flow.

A flow is a class whose methods are graph nodes. ``@start()`` marks the step
that opens the run, ``@listen(name)`` marks a step that runs after the named
step finishes, and ``kickoff()`` walks the graph once. Class-level
``@persist(store)`` snapshots the state after every step so a later run with the
same session id can pick it up.

The engine keeps two kinds of information during a run:

* **Application state** (``self.state``): the data, such as the current message.
* **Execution state** (``self.completed``): which nodes finished and what they
  returned.

For a bounded task those can share a lifetime, because both stop mattering when
the run ends. A conversation is different, and this module deliberately keeps
the two attached to the same instance so the failure that causes is
reproducible: call ``kickoff`` twice on one instance for two different messages
and the second call finds its nodes already marked complete, returning the
first answer without processing the second message. See
:mod:`flowrt.conversational` for the layer that separates the lifetimes.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional


def start() -> Callable[[Callable], Callable]:
    """Mark the method that opens the run."""

    def decorate(func: Callable) -> Callable:
        func.__flow_start__ = True
        return func

    return decorate


def listen(trigger: Any) -> Callable[[Callable], Callable]:
    """Mark a method that runs after ``trigger`` (a method or its name) finishes."""
    name = trigger if isinstance(trigger, str) else trigger.__name__

    def decorate(func: Callable) -> Callable:
        func.__flow_listen__ = name
        return func

    return decorate


class SnapshotStore:
    """Where ``@persist`` keeps snapshots, keyed by session id."""

    def __init__(self) -> None:
        self._snapshots: Dict[str, Dict[str, Any]] = {}

    def save(self, session_id: str, state: Dict[str, Any]) -> None:
        self._snapshots[session_id] = copy.deepcopy(state)

    def load(self, session_id: str) -> Optional[Dict[str, Any]]:
        snapshot = self._snapshots.get(session_id)
        return copy.deepcopy(snapshot) if snapshot is not None else None

    def clear(self) -> None:
        self._snapshots.clear()


def persist(store: SnapshotStore) -> Callable[[type], type]:
    """Class decorator: snapshot ``state`` to ``store`` after every method.

    Because the snapshot is written after *every* step, the latest row can
    represent the middle of a run rather than its final state. A later turn
    that restores it may miss updates the handler made afterwards. That is the
    third edge case the conversational layer has to handle.
    """

    def decorate(cls: type) -> type:
        cls.__flow_store__ = store
        return cls

    return decorate


class Flow:
    """Run the graph once per ``kickoff``. Execution state lives on the instance."""

    __flow_store__: Optional[SnapshotStore] = None

    def __init__(self, state: Optional[Dict[str, Any]] = None) -> None:
        self.state: Dict[str, Any] = dict(state or {})
        self.completed: Dict[str, Any] = {}
        """Execution state: method name -> returned output, for finished nodes."""

        self.trace: List[str] = []
        """Which methods actually ran, in order, across every kickoff."""

    # -- graph introspection ------------------------------------------------

    @classmethod
    def start_methods(cls) -> List[str]:
        return [name for name, member in _members(cls) if getattr(member, "__flow_start__", False)]

    @classmethod
    def listeners_of(cls, trigger: str) -> List[str]:
        return [name for name, member in _members(cls) if getattr(member, "__flow_listen__", None) == trigger]

    # -- running --------------------------------------------------------------

    def kickoff(self, inputs: Optional[Dict[str, Any]] = None) -> Any:
        """Walk the graph. Returns the output of the last node that ran or was cached.

        ``inputs`` are merged into ``state``. If ``inputs`` carries an ``id`` and
        the class is persisted, the run is treated as a checkpoint restore: the
        saved snapshot for that id is loaded and wins over the inputs, which is
        the right behaviour for resuming an interrupted task and the wrong one
        for a conversation, because the snapshot brings the previous turn's
        message back with it.
        """
        inputs = dict(inputs or {})
        session_id = inputs.get("id")
        store = self.__flow_store__
        self.state.update(inputs)
        if session_id is not None and store is not None:
            snapshot = store.load(str(session_id))
            if snapshot is not None:
                self.state.update(snapshot)

        last_output: Any = None
        for name in self.start_methods():
            last_output = self._run_from(name, session_id)
        return last_output

    def run_node(self, name: str, func: Callable[[], Any]) -> Any:
        """Run one node unless the record says it already finished.

        This is the whole execution-state mechanism: a node marked complete is
        trusted and its earlier output returned without running ``func`` again.
        """
        if name in self.completed:
            return self.completed[name]
        output = func()
        self.completed[name] = output
        self.trace.append(name)
        return output

    def _run_from(self, name: str, session_id: Optional[str]) -> Any:
        already = name in self.completed
        output = self.run_node(name, getattr(self, name))
        if not already:
            self._snapshot(session_id)
        for listener in self.listeners_of(name):
            output = self._run_from(listener, session_id)
        return output

    def _snapshot(self, session_id: Optional[str]) -> None:
        store = self.__flow_store__
        if store is not None and session_id is not None:
            store.save(str(session_id), self.state)

    # -- what the conversational layer needs --------------------------------

    def reset_run_state(self) -> None:
        """Forget which nodes completed. Application state is untouched."""
        self.completed.clear()


def _members(cls: type):
    for name in dir(cls):
        if name.startswith("_"):
            continue
        member = getattr(cls, name, None)
        if callable(member):
            yield name, member
