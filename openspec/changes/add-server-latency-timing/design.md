# Design

## Context

`WebsocketPolicyServer._handler` sends the metadata frame, then loops: receive → `msgpack_numpy.unpackb` →
`_route_message` → pack → send. `_route_message` turns each message into a reply dict and catches policy errors, so
it never raises. For inference it calls `PolicyServer.predict_action`, which returns `{"actions", **rtc_metadata}`,
and spreads that into the reply. Nothing is timed today. The field names and their meaning are copied from
trossen-webapp's `inference_server/protocol.py` and `starvla/policy.py`, which follow openpi. See proposal.md - Why.

## Diagrams

```mermaid
flowchart LR
  client[robot client] -->|msgpack request| handler[WebsocketPolicyServer._handler]:::changed
  handler -->|decoded msg| route[_route_message]:::changed
  route -->|infer| policy[PolicyServer.predict_action]
  policy -->|actions + rtc_*| route
  route -->|reply + policy_timing| handler
  handler -->|reply + server_timing| client
  classDef new stroke:#00c389,stroke-width:2px
  classDef changed stroke:#6400ff,stroke-width:2px
  classDef removed stroke:#e5484d,stroke-width:2px,stroke-dasharray:4 3
```

Caption: only the two methods of the websocket server change. `_route_message` times the policy call, `_handler`
times the routing and the whole cycle, and `PolicyServer` is not touched.

```mermaid
sequenceDiagram
  participant C as robot client
  participant H as _handler
  participant R as _route_message
  participant P as PolicyServer
  Note over H: cycle_start (before recv)
  C->>H: request N (msgpack)
  Note over H: route_start (after unpackb)
  H->>R: msg
  R->>P: predict_action(examples)
  P-->>R: actions, rtc_*
  Note over R: policy_timing.infer_ms
  R-->>H: reply
  Note over H: server_timing.infer_ms = now - route_start<br/>prev_total_ms = cycle N-1
  H->>C: reply N
  Note over H: cycle N total = now - cycle_start
```

Caption: `prev_total_ms` in reply N is cycle N-1. It runs from when the server started waiting for request N-1 until
reply N-1 was sent, so it also includes any time the client took before sending N-1.

## Goals / Non-Goals

**Goals:**

- Send the same `server_timing` / `policy_timing` fields as trossen-webapp, with the same meaning, so one client
  reads both servers.
- No change to existing fields, the metadata frame, or `PolicyServer`.

**Non-Goals:**

- A per-stage breakdown (preprocess / model / postprocess). The user chose the trossen-webapp fields only.
- Client-side changes, logging timing on the server, or aggregate statistics (p50 / p95).
- Advertising timing in the connection metadata.

## Decisions

- **Time in the websocket server, not in `PolicyServer`**, over adding `policy_timing` inside
  `PolicyServer.predict_action` as trossen-webapp's policies do. Every policy served by this server gets the field
  with no change of its own, and the RTC tests that compare `predict_action`'s whole result stay untouched. A policy
  that does return its own `policy_timing` keeps it: the server only adds the field when the policy's result does not
  already have one.
- **`server_timing.infer_ms` covers `_route_message` only**, over starting the clock at `recv`. This is the window
  trossen-webapp and openpi time. Decoding and sending are covered by `prev_total_ms` and the client's round trip.
- **`prev_total_ms` starts before `recv`**, as in openpi and trossen-webapp, over starting after the request
  arrives. That keeps the meaning identical across servers. The cost is that it includes the client's gap between
  requests (see Risks).
- **Add `server_timing` to every msgpack reply**, ping/reset/error included, over inference replies only. The
  handler sets it in one place for whatever `_route_message` returns, which is simpler and gives a usable ping
  latency.
- **`time.monotonic()`**, as trossen-webapp does, over `perf_counter`. It is immune to wall-clock jumps, and its
  resolution on Linux is far below a millisecond. `predict_action` ends in `.cpu().numpy()`, which waits for the
  GPU, so the wall-clock time includes the GPU work.

## Risks / Trade-offs

- [`prev_total_ms` includes the client's idle time between requests, so it is not pure server time] → this is the
  openpi meaning, kept on purpose. DEPLOYMENT.md says so, and `server_timing.infer_ms` gives the pure server figure.
- [`policy_timing.infer_ms` also includes `PolicyServer`'s console print of the action chunk, and debug dumps when
  `--debug_dir` is on] → the print is small next to the model call. The `--debug_dir` cost is documented, and that mode is for
  diagnosis only.
- [A client that rejects unknown keys] → the openpi client and trossen-webapp's ignore them. This is called out in
  the PR as a protocol addition.
- [Runs on the robot's inference host] → no behaviour change to actions. A short real-robot or real-client log with
  the new fields goes in the PR as evidence.

## Migration Plan

Nothing to migrate: the fields are added on deploy, and a rollback removes them. Clients need no change.
