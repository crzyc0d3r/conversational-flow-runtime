"""The conversational runtime: sessions, routing, output separation, tracing."""

import json

import cli
from flowrt.conversational import ConversationalFlow, route
from flowrt.router import Router, keyword_classifier, tokenize
from flowrt.session import ConversationState, InMemorySessionStore, JsonFileSessionStore
from flowrt.support import FakeWeb, OrderService, PolicyRetriever, SupportFlow, SupportState, scripted_conversation
from flowrt.trace import SessionTracer


# -- sessions ------------------------------------------------------------------

def test_state_round_trips_and_ignores_unknown_keys():
    state = SupportState(last_order_id="4471")
    state.append_user_message("hi")
    state.append_assistant_message("hello")
    data = json.loads(state.snapshot())
    data["stale_field"] = 1
    again = SupportState.from_dict(data)
    assert again.last_order_id == "4471" and again.messages == state.messages


def test_private_results_stay_out_of_history():
    state = ConversationState()
    state.append_agent_result("researcher", {"raw": "x" * 500}, visibility="private")
    assert state.messages == [] and len(state.events) == 1
    assert state.agent_threads["researcher"][0]["content"] == {"raw": "x" * 500}
    state.append_agent_result("summarizer", "short answer", visibility="public")
    assert state.messages == [{"role": "assistant", "content": "short answer"}]


def test_history_window_and_summary():
    state = ConversationState()
    for i in range(10):
        state.append_user_message(f"q{i}")
        state.append_assistant_message(f"a{i}")
    assert len(state.history(4)) == 4
    state.summarise_older(keep=4)
    assert len(state.messages) == 5
    assert state.messages[0]["role"] == "system" and "q0" in state.messages[0]["content"]
    assert state.messages[-1] == {"role": "assistant", "content": "a9"}


def test_stores(tmp_path):
    memory = InMemorySessionStore()
    files = JsonFileSessionStore(tmp_path / "sessions")
    for store in (memory, files):
        assert store.load("s1", SupportState) is None
        state = SupportState(last_order_id="1")
        state.append_user_message("hi")
        store.save("s1", state)
        loaded = store.load("s1", SupportState)
        assert loaded.last_order_id == "1" and loaded.messages == state.messages
        assert store.ids() == ["s1"]
        store.delete("s1")
        assert store.load("s1", SupportState) is None


# -- routing -------------------------------------------------------------------

def test_rules_beat_the_classifier_and_invalid_labels_fall_back():
    calls = []

    def classifier(message, catalogue, history):
        calls.append(message)
        return "made-up-route" if "weird" in message else "b"

    router = Router(catalogue={"a": "A", "b": "B", "converse": "chat"},
                    rules=[(r"^hello", "a")], classifier=classifier, default="converse")
    assert router.route("hello there").route == "a"
    assert router.route("hello there").mechanism == "rule"
    assert calls == []
    decision = router.route("something")
    assert (decision.route, decision.mechanism) == ("b", "classifier")
    weird = router.route("weird request")
    assert (weird.route, weird.mechanism) == ("converse", "default") and "invalid label" in weird.reason
    assert router.calls == 2


def test_a_failing_classifier_does_not_end_the_turn():
    def boom(message, catalogue, history):
        raise RuntimeError("provider down")

    router = Router(catalogue={"converse": "chat"}, classifier=boom)
    decision = router.route("anything")
    assert decision.route == "converse" and "classifier failed" in decision.reason


def test_keyword_classifier_abstains_on_ties_and_misses():
    classify = keyword_classifier({"x": ["apple"], "y": ["pear"]})
    assert classify("I like apple", {}, []) == "x"
    assert classify("apple and pear", {}, []) == ""
    assert classify("nothing", {}, []) == ""


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Returns are accepted within 30 days") == {"return", "accept", "day"}
    assert "the" not in tokenize("the desks")


# -- the conversational flow -----------------------------------------------------

def test_route_catalogue_comes_from_handler_docstrings():
    catalogue = SupportFlow.route_catalogue()
    assert set(catalogue) == {"converse", "end", "answer_from_history", "lookup_order", "research_delay",
                              "return_policy"}
    assert catalogue["lookup_order"].startswith("Questions about a specific order")


def test_multi_turn_continuity_through_the_session_not_the_run():
    flow = SupportFlow()
    first = flow.handle_turn("Where is order 4471?", "c1")
    assert "Order 4471" in first and flow.state.last_route == "lookup_order"
    # The follow-up carries no order number; it resolves through the session.
    second = flow.handle_turn("Has that arrived yet?", "c1")
    assert flow.state.last_route == "lookup_order"
    assert "Order 4471" in second and "in transit" in second
    assert flow.state.last_order_id == "4471" and flow.state.turn == 2
    # Each turn actually executed: the run record was reset between them.
    assert flow.trace == ["lookup_order", "lookup_order"]
    assert flow.orders.calls == 2


def test_sessions_do_not_bleed_into_each_other():
    flow = SupportFlow()
    flow.handle_turn("Where is order 4471?", "dana")
    reply = flow.handle_turn("Has that arrived yet?", "priya")
    assert "Which order do you mean" in reply
    assert flow.store.load("dana", SupportState).last_order_id == "4471"
    assert flow.store.load("priya", SupportState).last_order_id is None


def test_routing_controls_the_expensive_path():
    flow = SupportFlow()
    session = "cost"
    flow.handle_turn("Where is order 4471?", session)
    for _ in range(5):
        flow.handle_turn("Has that arrived yet?", session)  # clarifications
    assert flow.web.calls == 0
    flow.handle_turn("Why is it delayed?", session)
    assert flow.state.last_route == "research_delay" and flow.web.calls == 1
    assert "UPS" in flow.state.messages[-1]["content"]


def test_private_work_is_traceable_but_not_in_history():
    flow = SupportFlow()
    flow.handle_turn("Where is order 4471?", "p")
    flow.handle_turn("Why is it delayed?", "p")
    state = flow.store.load("p", SupportState)
    kinds = {e["kind"] for e in state.events}
    assert {"lookup", "research", "summary"} <= kinds
    assert set(state.agent_threads) >= {"researcher", "summarizer", "order-service"}
    visible = [m for m in state.messages if m["role"] == "assistant"]
    assert len(visible) == 2
    assert all("query" not in m["content"] for m in visible)


def test_return_policy_uses_retrieval_made_specific_by_session_data():
    flow = SupportFlow()
    flow.handle_turn("Where is order 4471?", "r")
    reply = flow.handle_turn("Can I return it if I don't like it?", "r")
    assert flow.state.last_route == "return_policy"
    assert "restocking" in reply and flow.retriever.calls == 1


def test_answer_from_history_reads_history_and_calls_nothing():
    flow = SupportFlow()
    flow.handle_turn("Where is order 4471?", "h")
    flow.handle_turn("Why is it delayed?", "h")
    flow.handle_turn("Can I return it if I don't like it?", "h")
    web_calls, lookups = flow.web.calls, flow.orders.calls
    reply = flow.handle_turn("Can you repeat what you said about the delay?", "h")
    assert flow.state.last_route == "answer_from_history"
    assert reply.startswith("As I mentioned:") and "UPS" in reply
    assert (flow.web.calls, flow.orders.calls) == (web_calls, lookups)


def test_scripted_conversation_ends_the_session_and_exports_one_trace():
    tracer = SessionTracer()
    flow = SupportFlow(tracer=tracer)
    routes = []
    for message in scripted_conversation():
        flow.handle_turn(message, "demo")
        routes.append(flow.state.last_route)
    assert routes == ["lookup_order", "lookup_order", "research_delay", "return_policy",
                      "answer_from_history", "end"]
    assert tracer.open == {} and len(tracer.exported) == 1
    trace = tracer.exported[0]
    assert trace.finalized and trace.turn == 6
    assert [s.name for s in trace.spans if s.kind == "route"] == routes
    assert any(s.kind == "tool" and s.name == "web.search" for s in trace.spans)


def test_deferred_finalization_and_the_other_closing_paths(tmp_path):
    export = tmp_path / "traces.jsonl"
    tracer = SessionTracer(export_path=export, defer_finalization=True)
    flow = SupportFlow(tracer=tracer)
    flow.handle_turn("Where is order 4471?", "open-1")
    flow.handle_turn("Where is order 5108?", "open-2")
    assert set(tracer.open) == {"open-1", "open-2"} and tracer.exported == []
    # a dropped connection: the application closes it explicitly
    assert flow.end_session("open-1").session_id == "open-1"
    assert flow.end_session("open-1") is None  # idempotent
    # an abandoned session: closed by an idle sweep
    stale = tracer.finalize_idle(idle_seconds=0.0)
    assert [t.session_id for t in stale] == ["open-2"]
    lines = export.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["session_id"] == "open-1"


def test_non_deferred_tracing_closes_every_turn():
    tracer = SessionTracer(defer_finalization=False)
    flow = SupportFlow(tracer=tracer, defer_trace_finalization=False)
    flow.handle_turn("Where is order 4471?", "nd")
    flow.handle_turn("Has that arrived yet?", "nd")
    assert len(tracer.exported) == 2 and tracer.open == {}


def test_custom_flow_can_override_a_built_in_route():
    class Custom(ConversationalFlow):
        @route("end")
        def end(self, message, state):
            """Custom goodbye."""
            return "custom bye"

    flow = Custom(rules=[(r"bye", "end")])
    assert flow.handle_turn("bye", "x") == "custom bye"
    assert Custom.route_catalogue()["end"] == "Custom goodbye."


def test_cli_commands_run(capsys):
    assert cli.main(["bug"]) == 0
    out = capsys.readouterr().out
    assert out.count("answering: Where is order 4471?") >= 3 and "answering: Has that arrived yet?" in out
    assert cli.main(["chat", "--private"]) == 0
    out = capsys.readouterr().out
    assert "route: research_delay" in out and "[private] researcher" in out
    assert cli.main(["trace"]) == 0
    assert "finalized" in capsys.readouterr().out


def test_support_pieces_in_isolation():
    orders = OrderService()
    assert orders.lookup("4472")["status"] == "delivered" and orders.lookup("0000") is None
    retriever = PolicyRetriever()
    assert retriever.retrieve("refund timing")[0][0] == "refund-timing"
    assert retriever.retrieve("zzz") == []
    assert "UPS" in FakeWeb().search("ups ohio") and "No carrier" in FakeWeb().search("dhl")
