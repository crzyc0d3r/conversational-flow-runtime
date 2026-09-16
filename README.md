# conversational-flow-runtime

Why a multi-turn agent needs more than a task graph, shown as a runnable
system: the failure where a persisted flow replays its first answer on the
second turn, the two leaks underneath it, and a conversational runtime that
gives every message a fresh graph run while preserving the session around it.
Standard library only.

## What this is and why

Agent frameworks represent one run as a graph. A call enters the graph, moves
through its nodes, and returns an answer. That works for bounded tasks such as
parsing a document and writing a summary. A conversation does not follow the
same lifecycle: every message starts another graph run, while the session must
retain enough context to connect that run to the previous ones.

The trap is that one flow object holds two kinds of information with different
lifetimes. **Application state** (the current message, domain data) should
survive across turns. **Execution state** (which nodes finished and what they
returned) should reset. Persist the flow and call it again for the next
message, and the second call finds its nodes already marked complete:

```
expected                              actual
answering: Where is order 4471?       answering: Where is order 4471?
answering: Has that arrived yet?      answering: Where is order 4471?
```

Two leaks produce that. The completed-node record leaks execution progress:
the answer step never runs, the engine trusts the record and returns the
earlier result. And the checkpoint restore leaks data: `kickoff(inputs={"id":
...})` is a restore, so the first run's snapshot comes back and brings the old
message with it, which is why clearing the record alone is not enough. Both
come from a finished run remaining active during the next one.

The fix is a layer that separates the lifetimes. `ConversationalFlow.handle_turn`
restores the session, resets per-turn execution state, places the latest message
into the new run, routes it, runs the handler, records the reply, and saves the
session. Four pieces make that a production runtime rather than a patch:

| Piece | What it does | Where |
| --- | --- | --- |
| Session | Identifies the conversation; restores history and domain data per run; never restores execution progress | `flowrt/session.py` |
| Router | Decides what the latest message needs before the expensive path begins; deterministic rules first, a classifier second, a default route always | `flowrt/router.py` |
| Output layer | Keeps agent scratch work (`append_agent_result(visibility="private")`) out of the history the next turn reads (`append_assistant_message`) | `flowrt/session.py` |
| Session trace | One trace across turns, with deferred finalisation and explicit closing paths for goodbyes, dropped connections and abandoned sessions | `flowrt/trace.py` |

The reference implementation of this pattern is CrewAI's
[conversational flows](https://docs.crewai.com/en/guides/flows/conversational-flows)
(experimental in CrewAI 1.15.6), and `integrations/crewai_flow.py` maps this
repository's runtime onto that API one concept at a time.

## Architecture

```mermaid
flowchart TD
    MSG["message + session id"] --> RESTORE["1. restore session<br/>history + domain data<br/>(never execution progress)"]
    RESTORE --> RESET["2. reset run state<br/>completed nodes cleared"]
    RESET --> APPEND["3. append user message"]
    APPEND --> ROUTER{"4. router"}

    ROUTER -->|"rule: order #NNNN"| LOOKUP["lookup_order<br/>SQLite order service"]
    ROUTER -->|"classifier: delay / why"| RESEARCH["research_delay<br/>researcher -> summarizer<br/>web access"]
    ROUTER -->|"classifier: return / refund"| POLICY["return_policy<br/>retrieval over policy docs"]
    ROUTER -->|"classifier: repeat / you said"| HIST["answer_from_history<br/>reads history, no tools"]
    ROUTER -->|"rule: bye"| END["end"]
    ROUTER -->|"default"| CONV["converse"]

    LOOKUP --> OUT
    RESEARCH -->|"private events + agent threads"| PRIV[("state.events<br/>state.agent_threads")]
    RESEARCH --> OUT
    POLICY --> OUT
    HIST --> OUT
    END --> FIN["finalize + export trace"]
    CONV --> OUT

    OUT["5. reply -> history<br/>6. save session"] --> TRACE[("session trace<br/>route / handler / tool / reply<br/>spans, open across turns")]
    MSG -.next turn.-> RESTORE
```

## Code map

| File | Responsibility |
| --- | --- |
| `cli.py` | `bug` reproduces the replayed answer and both leaks; `chat` runs the scripted conversation with routing shown; `trace` adds the session-level trace; `repl` is interactive with file-backed sessions. |
| `flowrt/flow.py` | A small task-graph engine with `@start`, `@listen`, class-level `@persist`, and `kickoff`. Execution state lives on the instance and the checkpoint restore wins over inputs, deliberately, so the failure is reproducible. |
| `flowrt/session.py` | `ConversationState` (history, last route, private `events` and `agent_threads`, the history window and summary policy) and the session stores: in-memory, and one JSON file per session for multi-worker deployments. |
| `flowrt/router.py` | `Router` with deterministic rules, a pluggable classifier validated against the route catalogue, and a default for failed calls and invalid labels. `keyword_classifier` stands in for the small routing model. |
| `flowrt/conversational.py` | `ConversationalFlow.handle_turn`, the `@route` decorator whose docstrings build the catalogue, the built-in `converse` / `end` / `answer_from_history` routes, and traced tool calls. |
| `flowrt/trace.py` | `SessionTracer`: one open trace per session, spans per turn, deferred finalisation, and the three closing paths (`finalize`, `finalize_idle`, `finalize_all`) with JSONL export. |
| `flowrt/support.py` | The demo domain: an SQLite order service, keyword retrieval over policy documents, a fake web, `SupportState` with `last_order_id`, and `SupportFlow` with the three costly routes. |
| `integrations/crewai_flow.py` | The same assistant on `crewai.experimental.ConversationalFlow`, with the concept-by-concept mapping. Not imported by the tests. |
| `tests/test_flow_bug.py` | The replay bug, each leak in isolation, and why a fresh instance alone does not fix a persisted flow. |
| `tests/test_runtime.py` | Session continuity through `last_order_id`, session isolation, routing cost control, private outputs staying out of history, retrieval made specific by session data, tracing paths, route overriding, and the CLI. |

How it fits together: `flow.py` is the graph engine and `conversational.py`
is the only code that calls `reset_run_state` and `run_node` around a session;
`session.py`, `router.py` and `trace.py` know nothing about each other, and
`support.py` is just a `ConversationalFlow` subclass with three handlers.

## Running it

```bash
python cli.py bug
python cli.py chat --private
python cli.py trace --export traces.jsonl
python cli.py repl --sessions ./sessions
pip install -r requirements.txt && pytest -q
```

`chat` sends six messages through one session. The turn to watch is the
second: "Has that arrived yet?" carries no order number and resolves through
`last_order_id`, stored by the first turn, while the graph's completed-node
record was reset so the turn actually executed. The remaining turns show the
router keeping clarifications off the research path (a session with fifteen
clarifications and two research questions runs the research path twice, not
seventeen times), the research crew's findings landing in private events rather
than history, and the goodbye closing and exporting the session trace.

## Production properties

* **Multi-turn continuity.** Conversation data survives across runs; the
  completed-method record resets before each turn.
* **Controlled execution.** The router adds a model call to every turn, so its
  value depends on the paths it avoids; deterministic rules handle explicit
  intents for free, and an invalid or failed classification falls back rather
  than raising in a customer turn.
* **Clean context.** Later turns receive the visible conversation, not the
  research log behind it. History still grows, so `history_window` folds older
  turns into a summary line; that summary belongs to the conversation, while
  durable facts for later sessions belong to memory, which has its own retention
  policy and is out of scope here.
* **Session-level debugging.** One trace follows routing, execution and replies
  across turns. A deferred trace must eventually close, so the runtime finalises
  on an explicit goodbye, on `end_session` for dropped connections, and on
  `finalize_idle` for abandoned sessions.

Session storage remains an application decision: the in-memory store stops
being reliable once several workers handle requests, because consecutive turns
can land on different processes, which is what the file-backed store is for.

## Upstream

- [CrewAI conversational flows](https://docs.crewai.com/en/guides/flows/conversational-flows)
  and [CrewAI](https://github.com/crewAIInc/crewAI)
- [ai-engineering-hub / conversational-support-flow](https://github.com/patchy631/ai-engineering-hub/tree/main/conversational-support-flow),
  the CrewAI demo this runtime reproduces offline
