"""The same support assistant on CrewAI's conversational flows.

CrewAI implements the contract in :mod:`flowrt.conversational` natively: instead
of calling one flow directly for every message, ``handle_turn()`` wraps each
kickoff with session restoration, per-turn execution reset, message handling,
routing, and deferred tracing. This module shows the mapping between the
offline runtime in this repository and that API.

The API is experimental in CrewAI 1.15.6 and lives under
``crewai.experimental``; pin that version (``pip install crewai==1.15.6``) if
you run this file, and expect to adjust names when it graduates. Nothing here is
imported by the tests, and the module degrades to an explanatory error when
CrewAI is not installed.

Mapping:

=====================================  =========================================
This repository                        CrewAI conversational flows
=====================================  =========================================
``ConversationalFlow.handle_turn``     ``ConversationalFlow.handle_turn(message, session_id)``
``ConversationState`` subclass         ``ConversationState`` subclass with domain fields
``@route("name")`` + docstring         handler listeners; route catalogue from docstrings
``converse`` / ``end`` /               the built-in routes, overridable by defining a
``answer_from_history``                handler with the same name
``append_agent_result(visibility=)``   ``append_agent_result(..., visibility="private")``
``append_assistant_message``           ``append_assistant_message()``
``SessionTracer(defer_finalization)``  ``defer_trace_finalization`` (default ``True``)
=====================================  =========================================
"""

from __future__ import annotations

import os
import sys
from typing import Optional

try:
    from crewai import Agent, Crew, Task
    from crewai.experimental import ConversationalFlow, ConversationState
    from crewai.flow.flow import listen
except ImportError as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "This module needs CrewAI 1.15.6 (pip install crewai==1.15.6). "
        f"Import failed: {exc}"
    ) from exc

from flowrt.support import CARRIER_NEWS, OrderService, PolicyRetriever

ROUTING_MODEL = os.environ.get("ROUTING_MODEL", "gpt-4o-mini")
CONVERSATION_MODEL = os.environ.get("CONVERSATION_MODEL", "gpt-4o")


class SupportState(ConversationState):
    """History and the last routing decision come from the base class; domain fields are ours."""

    last_order_id: Optional[str] = None
    customer: Optional[str] = None


class SupportFlow(ConversationalFlow[SupportState]):
    """E-commerce support with one session and routes that do different amounts of work."""

    configuration_prompt = (
        "You support customers of an online furniture store. Look orders up before guessing, "
        "research carrier delays only when the customer asks why something is late, and quote "
        "the return policy from the documents rather than from memory."
    )
    routing_model = ROUTING_MODEL
    conversation_model = CONVERSATION_MODEL
    defer_trace_finalization = True

    orders = OrderService()
    policies = PolicyRetriever()

    @listen("lookup_order")
    def lookup_order(self) -> str:
        """Questions about a specific order: where it is, its status, when it arrives."""
        message = self.state.messages[-1]["content"]
        digits = "".join(ch for ch in message if ch.isdigit())
        order_id = digits[:4] if len(digits) >= 4 else self.state.last_order_id
        if not order_id:
            return self.append_assistant_message("Which order do you mean? Please give me the number.")
        order = self.orders.lookup(order_id)
        if order is None:
            return self.append_assistant_message(f"I could not find an order {order_id}.")
        self.state.last_order_id = order_id
        self.append_agent_result("order-service", order, visibility="private")
        return self.append_assistant_message(
            f"Order {order_id} ({order['item']}) is {order['status']} with {order['carrier']}, "
            f"expected {order['eta']}.")

    @listen("research_delay")
    def research_delay(self) -> str:
        """Why a delivery is late or delayed; needs research against live carrier information."""
        researcher = Agent(role="Carrier researcher", goal="Find current carrier delay advisories",
                           backstory="You query live sources and record exactly what you found.",
                           llm=self.conversation_model)
        summarizer = Agent(role="Support writer", goal="Turn findings into a short customer answer",
                           backstory="You write two calm sentences a customer can act on.",
                           llm=self.conversation_model)
        question = self.state.messages[-1]["content"]
        research = Task(description=f"Research carrier delays relevant to: {question}. "
                                    f"Known advisories: {CARRIER_NEWS}",
                        expected_output="A bullet list of findings with sources", agent=researcher)
        summary = Task(description="Summarise the findings for the customer in two sentences.",
                       expected_output="Two sentences", agent=summarizer, context=[research])
        crew = Crew(agents=[researcher, summarizer], tasks=[summary, research])
        result = crew.kickoff()
        # Both outputs come from the same crew run but serve different consumers.
        self.append_agent_result("researcher", str(research.output), visibility="private")
        return self.append_assistant_message(str(result))

    @listen("return_policy")
    def return_policy(self) -> str:
        """Questions about returns, refunds, exchanges or restocking fees."""
        docs = self.policies.retrieve(self.state.messages[-1]["content"])
        self.append_agent_result("policy-rag", [d for d, _ in docs], visibility="private")
        return self.append_assistant_message(" ".join(text for _, text in docs) or "No matching policy.")


def main() -> int:
    flow = SupportFlow()
    session_id = "customer-42"
    try:
        for message in ("Where is order 4471?", "Has that arrived yet?", "Why is it delayed?",
                        "Can I return it if I don't like it?", "Thanks, bye"):
            print(f"you:   {message}")
            print(f"agent: {flow.handle_turn(message, session_id=session_id)}")
    finally:
        # defer_trace_finalization keeps one trace batch open across turns; an
        # explicit exit must still close it, hence the finally. The method name
        # is the part most likely to change while the API is experimental.
        close = getattr(flow, "finalize_trace", None) or getattr(flow, "end_session", None)
        if close is not None:
            close(session_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
