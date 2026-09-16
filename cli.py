"""Command line.

    python cli.py bug        # reproduce the replayed-answer failure, then the two leaks under it
    python cli.py chat       # the scripted multi-turn support conversation, with routing
    python cli.py trace      # the same conversation, then the session-level trace
    python cli.py repl       # type messages yourself (offline stand-ins for models and web)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from flowrt.flow import Flow, SnapshotStore, listen, persist, start
from flowrt.session import JsonFileSessionStore
from flowrt.support import SupportFlow, scripted_conversation
from flowrt.trace import SessionTracer

SNAPSHOTS = SnapshotStore()


@persist(SNAPSHOTS)
class OneShotSupportFlow(Flow):
    """The flow that works for a bounded task and fails for a conversation."""

    @start()
    def receive(self) -> str:
        return self.state["message"]

    @listen(receive)
    def answer(self) -> str:
        return f"answering: {self.state['message']}"


def cmd_bug(args: argparse.Namespace) -> int:
    SNAPSHOTS.clear()
    print("expected:")
    print("  answering: Where is order 4471?")
    print("  answering: Has that arrived yet?")
    print()
    flow = OneShotSupportFlow()
    print("same instance, two kickoffs, same session id (the reported failure):")
    print("  " + flow.kickoff(inputs={"id": "s-1", "message": "Where is order 4471?"}))
    print("  " + flow.kickoff(inputs={"id": "s-1", "message": "Has that arrived yet?"}))
    print(f"  methods that actually ran: {flow.trace}")
    print()
    print("leak 1, the completed-method record: clear it and run again...")
    flow.reset_run_state()
    print("  " + flow.kickoff(inputs={"id": "s-1", "message": "Has that arrived yet?"}))
    print("  the answer step ran this time, but the restored snapshot brought the old message back.")
    print()
    print("leak 2, the checkpoint restore: a fresh instance with no snapshot to restore...")
    SNAPSHOTS.clear()
    fresh = OneShotSupportFlow()
    print("  " + fresh.kickoff(inputs={"id": "s-1", "message": "Has that arrived yet?"}))
    print()
    print("Both leaks come from a finished run staying active during the next one. The")
    print("conversational layer resets execution state per turn and restores only session")
    print("data, never the previous message. Run `python cli.py chat` to see it.")
    return 0


def run_conversation(flow: SupportFlow, session_id: str, messages: List[str], show_private: bool) -> None:
    for message in messages:
        reply = flow.handle_turn(message, session_id)
        state = flow.state
        print(f"you:   {message}")
        print(f"route: {state.last_route}")
        if show_private:
            for event in state.events:
                if event["turn"] == state.turn:
                    print(f"       [private] {event['agent']}: {str(event['content'])[:90]}")
        print(f"agent: {reply}")
        print()


def cmd_chat(args: argparse.Namespace) -> int:
    flow = SupportFlow()
    run_conversation(flow, args.session, scripted_conversation(), show_private=args.private)
    state = flow.store.load(args.session, flow.state_class)
    if state is not None:
        print(f"history holds {len(state.messages)} messages; {len(state.events)} private records stayed out of it")
        print(f"web searches: {flow.web.calls}   order lookups: {flow.orders.calls}   "
              f"router model calls: {flow.router.calls}")
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    tracer = SessionTracer(export_path=Path(args.export) if args.export else None)
    flow = SupportFlow(tracer=tracer)
    run_conversation(flow, args.session, scripted_conversation(), show_private=False)
    exported = tracer.exported
    if not exported:  # the transcript ends with a goodbye, so this should not happen
        flow.end_session(args.session)
        exported = tracer.exported
    print(exported[-1].summary())
    if args.export:
        print(f"\nwrote {args.export}")
    return 0


def cmd_repl(args: argparse.Namespace) -> int:
    store = JsonFileSessionStore(Path(args.sessions)) if args.sessions else None
    flow = SupportFlow(store=store) if store else SupportFlow()
    print("type a message; 'bye' ends the session and exports its trace; Ctrl-D quits")
    try:
        while True:
            try:
                message = input("> ").strip()
            except EOFError:
                break
            if not message:
                continue
            print(flow.handle_turn(message, args.session))
            if flow.state.last_route == "end":
                break
    finally:
        flow.end_session(args.session)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", default="customer-42")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("bug", help="reproduce the replayed answer")
    chat = sub.add_parser("chat", help="scripted multi-turn conversation")
    chat.add_argument("--private", action="store_true", help="also show the private agent records")
    trace = sub.add_parser("trace", help="conversation plus the session-level trace")
    trace.add_argument("--export", help="append the finalized trace to this JSONL file")
    repl = sub.add_parser("repl", help="interactive session")
    repl.add_argument("--sessions", help="directory for file-backed sessions")
    args = parser.parse_args(argv)
    commands = {"bug": cmd_bug, "chat": cmd_chat, "trace": cmd_trace, "repl": cmd_repl}
    if args.command is None:
        parser.print_help()
        return 0
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
