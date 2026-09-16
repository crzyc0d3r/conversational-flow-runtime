"""The failure first: a one-shot flow reused across turns replays its first answer."""

from flowrt.flow import Flow, SnapshotStore, listen, persist, start

STORE = SnapshotStore()


@persist(STORE)
class OneShot(Flow):
    @start()
    def receive(self) -> str:
        return self.state["message"]

    @listen(receive)
    def answer(self) -> str:
        return f"answering: {self.state['message']}"


def setup_function(_):
    STORE.clear()


def test_a_single_run_walks_the_graph_in_order():
    flow = OneShot()
    assert flow.kickoff(inputs={"id": "s", "message": "hi"}) == "answering: hi"
    assert flow.trace == ["receive", "answer"]
    assert set(flow.completed) == {"receive", "answer"}


def test_second_kickoff_on_the_same_instance_replays_the_first_answer():
    flow = OneShot()
    first = flow.kickoff(inputs={"id": "s", "message": "Where is order 4471?"})
    second = flow.kickoff(inputs={"id": "s", "message": "Has that arrived yet?"})
    assert first == "answering: Where is order 4471?"
    assert second == "answering: Where is order 4471?"  # the reported bug
    assert flow.trace == ["receive", "answer"]  # the answer step never ran again


def test_leak_one_is_the_completed_record():
    flow = OneShot()
    flow.kickoff(inputs={"id": "s", "message": "first"})
    flow.reset_run_state()
    # With the record cleared the graph runs again...
    flow.kickoff(inputs={"id": "s", "message": "second"})
    assert flow.trace == ["receive", "answer", "receive", "answer"]


def test_leak_two_is_the_checkpoint_restore():
    flow = OneShot()
    flow.kickoff(inputs={"id": "s", "message": "first"})
    flow.reset_run_state()
    # ...but the restored snapshot brings the previous message back with it.
    assert flow.kickoff(inputs={"id": "s", "message": "second"}) == "answering: first"


def test_without_a_snapshot_the_new_message_is_used():
    flow = OneShot()
    flow.kickoff(inputs={"id": "s", "message": "first"})
    STORE.clear()
    flow.reset_run_state()
    assert flow.kickoff(inputs={"id": "s", "message": "second"}) == "answering: second"


def test_a_fresh_instance_per_turn_avoids_both_leaks_only_without_persistence():
    a = OneShot()
    assert a.kickoff(inputs={"message": "first"}) == "answering: first"
    b = OneShot()
    assert b.kickoff(inputs={"message": "second"}) == "answering: second"
    # but a fresh instance that restores the session id inherits the old message
    c = OneShot()
    c.kickoff(inputs={"id": "s", "message": "first"})
    d = OneShot()
    assert d.kickoff(inputs={"id": "s", "message": "second"}) == "answering: first"


def test_snapshots_are_written_after_every_step():
    flow = OneShot()
    flow.kickoff(inputs={"id": "s", "message": "hi"})
    assert STORE.load("s") == {"id": "s", "message": "hi"}
    assert STORE.load("missing") is None


def test_run_node_memoises_by_name():
    flow = Flow()
    calls = []
    assert flow.run_node("n", lambda: calls.append(1) or "out") == "out"
    assert flow.run_node("n", lambda: calls.append(2) or "again") == "out"
    assert calls == [1]
    flow.reset_run_state()
    assert flow.run_node("n", lambda: "third") == "third"
