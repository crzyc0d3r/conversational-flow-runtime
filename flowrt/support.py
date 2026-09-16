"""The demo domain: an e-commerce support assistant with three routes of very different cost.

* ``lookup_order`` — a database lookup through an order-management service.
* ``research_delay`` — a two-agent research crew with web access (a researcher
  that queries live sources and records findings, and a summariser that turns
  them into a customer-facing answer). The expensive path.
* ``return_policy`` — retrieval over policy documents.

Plus the built-ins: ``converse``, ``answer_from_history`` and ``end``.

The load-bearing demonstration is the follow-up with no order number ("Has that
arrived yet?"). It resolves through ``last_order_id``, which the first turn
stored in the session, while the graph's completed-node record was reset so the
second turn actually executes instead of replaying the first answer.

Everything here runs offline. The "web" and the "models" are deterministic
stand-ins so the runtime behaviour, not a provider, is what the tests check.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .conversational import ConversationalFlow, route
from .router import keyword_classifier, tokenize
from .session import ConversationState

ORDERS = [
    ("4471", "Dana Whitfield", "standing desk", "in transit", "UPS", "2026-09-12", "Columbus, OH"),
    ("4472", "Dana Whitfield", "monitor arm", "delivered", "UPS", "2026-09-04", "Columbus, OH"),
    ("5108", "Priya Raman", "office chair", "processing", "FedEx", "2026-09-15", "Austin, TX"),
]

POLICIES = [
    ("returns-window", "Returns are accepted within 30 days of delivery for unused items in original packaging."),
    ("returns-furniture", "Furniture such as desks and chairs can be returned within 30 days; a 10 percent restocking "
                          "fee applies to assembled furniture."),
    ("refund-timing", "Refunds are issued to the original payment method within 5 business days of receiving the return."),
    ("damaged-items", "Damaged or defective items are replaced free of charge; report damage within 7 days of delivery."),
]

CARRIER_NEWS = {
    "ups": "UPS reports ground delays of 1-2 days across Ohio and Pennsylvania this week due to a regional hub outage.",
    "fedex": "FedEx reports normal operations; isolated delays in Texas from severe weather on September 9.",
}


class OrderService:
    """An order-management API wrapping an SQLite database."""

    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.execute("create table orders (id text primary key, customer text, item text, status text, "
                        "carrier text, eta text, destination text)")
        self.db.executemany("insert into orders values (?, ?, ?, ?, ?, ?, ?)", ORDERS)
        self.db.commit()
        self.calls = 0

    def lookup(self, order_id: str) -> Optional[Dict[str, str]]:
        self.calls += 1
        row = self.db.execute("select id, customer, item, status, carrier, eta, destination from orders where id = ?",
                              (order_id,)).fetchone()
        if row is None:
            return None
        keys = ("id", "customer", "item", "status", "carrier", "eta", "destination")
        return dict(zip(keys, row))

    def close(self) -> None:
        self.db.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.db.close()
        except Exception:  # noqa: BLE001
            pass


class PolicyRetriever:
    """Keyword retrieval over the policy documents; the RAG stand-in."""

    def __init__(self, documents: List[Tuple[str, str]] = POLICIES) -> None:
        self.documents = list(documents)
        self.calls = 0

    def retrieve(self, query: str, top_k: int = 2) -> List[Tuple[str, str]]:
        self.calls += 1
        words = tokenize(query)
        scored = []
        for doc_id, text in self.documents:
            overlap = len(words & tokenize(text))
            scored.append((overlap, doc_id, text))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [(doc_id, text) for overlap, doc_id, text in scored[:top_k] if overlap > 0]


class FakeWeb:
    """The researcher's live source. Counting calls is how the tests measure cost."""

    def __init__(self) -> None:
        self.calls = 0

    def search(self, query: str) -> str:
        self.calls += 1
        text = query.lower()
        for carrier, news in CARRIER_NEWS.items():
            if carrier in text:
                return news
        return "No carrier advisories found for that query."


@dataclass
class SupportState(ConversationState):
    """The session state, with the domain fields the handlers need."""

    last_order_id: Optional[str] = None
    customer: Optional[str] = None
    findings: List[str] = field(default_factory=list)


ORDER_ID = re.compile(r"\b(\d{4})\b")

ROUTING_KEYWORDS = {
    "lookup_order": ["order", "where is", "arrived", "delivered", "tracking", "status"],
    "research_delay": ["delay", "delayed", "why", "carrier", "ups", "fedex", "late"],
    "return_policy": ["return", "refund", "policy", "restocking", "exchange"],
    "answer_from_history": ["you said", "again", "repeat", "what did you"],
    "end": ["bye", "goodbye", "thanks", "thank you"],
}

DETERMINISTIC_RULES = [
    (r"^\s*(bye|goodbye|that'?s all|thanks,? bye)\b", "end"),
    (r"\border\s*#?\s*\d{4}\b", "lookup_order"),
]


class SupportFlow(ConversationalFlow):
    """The support assistant: one session, routes that do very different amounts of work."""

    state_class = SupportState
    configuration_prompt = (
        "You support customers of an online furniture store. Look orders up before guessing, "
        "research carrier delays only when the customer asks why something is late, and quote "
        "the return policy from the documents rather than from memory."
    )

    def __init__(self, orders: Optional[OrderService] = None, retriever: Optional[PolicyRetriever] = None,
                 web: Optional[FakeWeb] = None, **kwargs) -> None:
        kwargs.setdefault("classifier", keyword_classifier(ROUTING_KEYWORDS))
        kwargs.setdefault("rules", DETERMINISTIC_RULES)
        super().__init__(**kwargs)
        self.orders = orders or OrderService()
        self.retriever = retriever or PolicyRetriever()
        self.web = web or FakeWeb()

    # -- routes ----------------------------------------------------------------

    @route("lookup_order")
    def lookup_order(self, message: str, state: SupportState) -> str:
        """Questions about a specific order: where it is, its status, when it arrives."""
        match = ORDER_ID.search(message)
        order_id = match.group(1) if match else state.last_order_id
        if order_id is None:
            return "Which order do you mean? Please give me the four-digit order number."
        order = self.tool("orders.lookup", self.orders.lookup, order_id)
        if order is None:
            return f"I could not find an order {order_id}. Could you check the number?"
        state.last_order_id = order_id
        state.customer = order["customer"]
        state.append_agent_result("order-service", order, visibility="private", kind="lookup")
        if order["status"] == "delivered":
            return f"Order {order_id} ({order['item']}) was delivered on {order['eta']}."
        return (f"Order {order_id} ({order['item']}) is {order['status']} with {order['carrier']}, "
                f"expected {order['eta']} in {order['destination']}.")

    @route("research_delay")
    def research_delay(self, message: str, state: SupportState) -> str:
        """Why a delivery is late or delayed; needs research against live carrier information."""
        carrier = None
        if state.last_order_id:
            order = self.tool("orders.lookup", self.orders.lookup, state.last_order_id)
            carrier = order["carrier"] if order else None
        query = f"{carrier or ''} delay {message}".strip()
        # Agent 1, the researcher: queries live sources and records what it found.
        findings = self.tool("web.search", self.web.search, query)
        state.findings.append(findings)
        state.append_agent_result("researcher", {"query": query, "findings": findings},
                                  visibility="private", kind="research")
        # Agent 2, the summariser: turns the findings into the customer-facing answer.
        summary = f"Here is what I found: {findings}"
        if state.last_order_id:
            summary += f" Your order {state.last_order_id} may be affected."
        state.append_agent_result("summarizer", summary, visibility="private", kind="summary")
        return summary

    @route("return_policy")
    def return_policy(self, message: str, state: SupportState) -> str:
        """Questions about returns, refunds, exchanges or restocking fees."""
        query = message
        if state.last_order_id:
            # Domain data from an earlier turn makes the retrieval specific: "it"
            # means the standing desk, so the furniture policy ranks first.
            order = self.tool("orders.lookup", self.orders.lookup, state.last_order_id)
            if order:
                query = f"{message} {order['item']}"
        docs = self.tool("policies.retrieve", self.retriever.retrieve, query)
        if not docs:
            return "I could not find a policy that covers that. Could you rephrase?"
        state.append_agent_result("policy-rag", [d for d, _ in docs], visibility="private", kind="retrieval")
        return " ".join(text for _, text in docs)


def scripted_conversation() -> List[str]:
    """The demo transcript: each message exercises a different route."""
    return [
        "Where is order 4471?",
        "Has that arrived yet?",
        "Why is it delayed?",
        "Can I return it if I don't like it?",
        "Can you repeat what you said about the delay?",
        "Thanks, bye",
    ]
