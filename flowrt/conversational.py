"""The conversational layer: a fresh run for every message, one session around them.

``ConversationalFlow`` wraps each kickoff with the four pieces a multi-turn
agent needs and a one-shot graph lacks:

1. **Session** — identifies the conversation and restores the history and
   domain data each new run needs.
2. **Router** — sends the message to the appropriate execution path.
3. **Output layer** — separates internal agent work from the visible
   conversation, so tool calls and intermediate results stay traceable
   without filling the history.
4. **Session trace** — connects otherwise independent graph runs into one
   interaction.

The contract of :meth:`ConversationalFlow.handle_turn` is exactly the one the
broken flow violates: restore the conversation, reset per-run execution state,
place the latest message into the new run, route it, run the handler, record
the reply, save the session. Execution progress never crosses a turn boundary;
conversation data always does.

Handlers are ordinary methods decorated with ``@route("name")``. Their
docstrings become the route catalogue. Three routes are built in and can be
overridden by defining a handler with the same name: ``converse`` for ordinary
chat and follow-ups, ``end`` for goodbyes, and ``answer_from_history`` for
questions the history already answers.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional, Type

from .flow import Flow
from .router import Classifier, Router, tokenize
from .session import ConversationState, InMemorySessionStore, SessionStore
from .trace import SessionTrace, SessionTracer


def route(name: str) -> Callable[[Callable], Callable]:
    """Mark a method as the handler for a route. Its docstring describes when to use it."""

    def decorate(func: Callable) -> Callable:
        func.__route_name__ = name
        return func

    return decorate


class ConversationalFlow(Flow):
    """A flow that runs once per message while preserving the session around it."""

    state_class: Type[ConversationState] = ConversationState
    configuration_prompt: str = ""
    """Domain context and business rules handed to the router alongside the catalogue."""

    history_window: int = 20
    """Messages kept verbatim; older ones are folded into a summary line."""

    def __init__(self, store: Optional[SessionStore] = None, classifier: Optional[Classifier] = None,
                 rules: Optional[List] = None, tracer: Optional[SessionTracer] = None,
                 defer_trace_finalization: bool = True) -> None:
        super().__init__()
        self.store = store or InMemorySessionStore()
        self.tracer = tracer or SessionTracer(defer_finalization=defer_trace_finalization)
        self.tracer.defer_finalization = defer_trace_finalization
        self.router = Router(catalogue=self.route_catalogue(), rules=list(rules or []),
                             classifier=classifier, default="converse")
        self.state: ConversationState = self.state_class()  # type: ignore[assignment]
        self.session_id: Optional[str] = None
        self.current_trace: Optional[SessionTrace] = None

    # -- routes ----------------------------------------------------------------

    @classmethod
    def handlers(cls) -> Dict[str, Callable]:
        found: Dict[str, Callable] = {}
        for name in dir(cls):
            member = getattr(cls, name, None)
            route_name = getattr(member, "__route_name__", None)
            if route_name:
                found[route_name] = member
        return found

    @classmethod
    def route_catalogue(cls) -> Dict[str, str]:
        """Route name -> the first line of the handler's docstring."""
        catalogue: Dict[str, str] = {}
        for name, handler in cls.handlers().items():
            doc = inspect.getdoc(handler) or ""
            catalogue[name] = doc.splitlines()[0] if doc else ""
        return catalogue

    # -- the turn ------------------------------------------------------------

    def handle_turn(self, message: str, session_id: str) -> str:
        """Run the graph once for ``message`` inside session ``session_id``."""
        # 1. Restore the session, or open a new one.
        state = self.store.load(session_id, self.state_class) or self.state_class()
        self.state = state
        self.session_id = session_id
        # 2. Reset per-turn execution tracking so the graph runs instead of
        #    replaying cached outputs. Application state is untouched.
        self.reset_run_state()
        # 3. The latest message enters the new run, and the history.
        state.turn += 1
        state.append_user_message(message)
        with self.tracer.turn(session_id, message) as trace:
            self.current_trace = trace
            # 4. Route.
            decision = self.router.route(message, state.history(self.history_window))
            state.last_route = decision.route
            trace.add("route", decision.route, mechanism=decision.mechanism, reason=decision.reason)
            handler = self.handlers().get(decision.route) or self.handlers()["converse"]
            # 5. Run the handler as a graph node; it records private work and
            #    returns the visible reply. Because step 2 cleared the record,
            #    the node actually executes instead of returning a cached reply.
            with self.tracer.span(trace, "handler", decision.route):
                reply = self.run_node(decision.route, lambda: handler(self, message, state))
            # 6. The reply enters the history while the session trace stays open.
            state.append_assistant_message(reply)
            trace.add("reply", decision.route, characters=len(reply))
        state.summarise_older(self.history_window)
        self.store.save(session_id, state)
        # An explicit goodbye is one of the finalisation paths; the others are
        # end_session() for dropped connections and finalize_idle() for timeouts.
        if decision.route == "end" or not self.tracer.defer_finalization:
            self.tracer.finalize(session_id)
        return reply

    def end_session(self, session_id: str) -> Optional[SessionTrace]:
        """Close the session's trace batch and export it."""
        return self.tracer.finalize(session_id)

    # -- helpers handlers use ------------------------------------------------

    def tool(self, name: str, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Call a tool inside a traced span."""
        trace = self.current_trace
        if trace is None:
            return func(*args, **kwargs)
        with self.tracer.span(trace, "tool", name, arguments=_short(args, kwargs)) as span:
            result = func(*args, **kwargs)
            span.attributes["result_characters"] = len(str(result))
            return result

    # -- built-in routes -----------------------------------------------------

    @route("converse")
    def converse(self, message: str, state: ConversationState) -> str:
        """Ordinary chat, greetings and follow-ups that need no tool."""
        return "Happy to help. Ask me about an order, a delivery delay, or our return policy."

    @route("end")
    def end(self, message: str, state: ConversationState) -> str:
        """The customer is saying goodbye or has nothing further."""
        return "Thanks for contacting us. Goodbye!"

    @route("answer_from_history")
    def answer_from_history(self, message: str, state: ConversationState) -> str:
        """A question the conversation so far already answers; reads history, calls nothing."""
        previous = [m["content"] for m in state.messages if m["role"] == "assistant"]
        if not previous:
            return self.converse(message, state)
        asked = tokenize(message)
        # The most recent earlier reply that shares vocabulary with the question,
        # falling back to the last reply. No tool is called on this route.
        best = max(reversed(previous), key=lambda reply: len(asked & tokenize(reply)))
        if not asked & tokenize(best):
            best = previous[-1]
        return f"As I mentioned: {best}"


def _short(args: Any, kwargs: Any, limit: int = 120) -> str:
    text = ", ".join([repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()])
    return text if len(text) <= limit else text[:limit] + "..."
