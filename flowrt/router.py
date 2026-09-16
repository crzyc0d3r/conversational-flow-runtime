"""Intent routing: decide what the latest message needs before the expensive path begins.

One agent can hold every tool, but that makes the model decide when to search
during the run, and weak results trigger more tool calls and more model round
trips. A router makes the first decision up front and sends the message to a
narrower handler: an order question to a lookup handler with database access,
a carrier-delay question to a research handler with web access, a
clarification to a handler that reads the history and calls nothing else.

Two things about cost and failure are built in:

* **Deterministic rules run first.** They are cheaper and easier to test than
  a model when the intent is explicit ("bye", an order number in the text).
* **The classifier is never the only mechanism.** Its label is validated
  against the route catalogue, and a failed call or an invalid label falls
  back to a default route rather than raising inside a customer turn.

The route catalogue is built from handler docstrings, so route definitions
stay tied to executable code rather than drifting in a separate prompt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Classifier = Callable[[str, Dict[str, str], List[Dict[str, str]]], str]
"""``(message, catalogue, history) -> route label``. Stands in for the small routing model."""


@dataclass
class RouteDecision:
    route: str
    mechanism: str
    """``rule``, ``classifier`` or ``default``."""

    reason: str = ""


@dataclass
class Router:
    catalogue: Dict[str, str]
    """route name -> when to use it (from handler docstrings)."""

    rules: List[Tuple[str, str]] = field(default_factory=list)
    """``(regex, route)`` pairs, checked in order, case-insensitive."""

    classifier: Optional[Classifier] = None
    default: str = "converse"
    calls: int = 0
    """How many times the classifier was invoked; the router's cost."""

    def route(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> RouteDecision:
        for pattern, route in self.rules:
            if re.search(pattern, message, re.IGNORECASE):
                return RouteDecision(route, "rule", pattern)
        if self.classifier is not None:
            self.calls += 1
            try:
                label = str(self.classifier(message, self.catalogue, history or [])).strip()
            except Exception as exc:  # noqa: BLE001 - a failed call must not end the turn
                return RouteDecision(self.default, "default", f"classifier failed: {exc}")
            if label in self.catalogue:
                return RouteDecision(label, "classifier", label)
            return RouteDecision(self.default, "default", f"invalid label {label!r}")
        return RouteDecision(self.default, "default", "no classifier")


def keyword_classifier(keywords: Dict[str, Sequence[str]]) -> Classifier:
    """A stand-in for the small routing model: score routes by keyword hits.

    Ties and zero hits return an empty label so the router falls back, which is
    exactly how an unsure model call should be treated.
    """

    def classify(message: str, catalogue: Dict[str, str], history: List[Dict[str, str]]) -> str:
        text = message.lower()
        scores = {route: sum(1 for word in words if word in text) for route, words in keywords.items()}
        best = max(scores.values()) if scores else 0
        if best == 0:
            return ""
        winners = [route for route, score in scores.items() if score == best]
        return winners[0] if len(winners) == 1 else ""

    return classify


def catalogue_text(catalogue: Dict[str, str]) -> str:
    """The route list as a model would see it in the configuration prompt."""
    return "\n".join(f"- {name}: {description}" for name, description in catalogue.items())


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did", "do", "don", "for", "from",
    "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "that", "the", "this",
    "to", "was", "we", "what", "when", "will", "with", "within", "you", "your", "yet", "t", "s",
}


def tokenize(text: str) -> set:
    """Lower-cased content words with a light stem, shared by the retrieval stand-ins."""
    words = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in STOPWORDS:
            continue
        for suffix in ("ies", "ing", "ed", "es", "s"):
            if len(word) > len(suffix) + 2 and word.endswith(suffix):
                word = word[: -len(suffix)]
                break
        words.add(word)
    return words
