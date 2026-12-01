# Spec Delta

## Purpose

Lets a robot client see how long the policy server and its model took on each request, so it can separate model
time from network and serialisation time in the round trip it measures.

## ADDED Requirements

### Requirement: Every reply reports server handling time

Every msgpack reply the server sends in answer to a client message SHALL contain `server_timing.infer_ms`: a
non-negative number of milliseconds the server spent handling that message, from the decoded request to the built
reply (decoding and sending are outside it, as in openpi). The connection metadata frame and the plain-text traceback frame SHALL NOT carry it.

#### Scenario: Inference reply carries server time

- **WHEN** a client sends an inference request and the policy returns actions
- **THEN** the reply contains `server_timing` with a non-negative `infer_ms`, next to the unchanged `status`, `ok`,
  `type`, `request_id` and `actions`

#### Scenario: Ping, reset and error replies carry server time

- **WHEN** a client sends a `ping`, a `reset`, a message of unknown type, or an inference request the policy fails on
- **THEN** the reply contains `server_timing.infer_ms`, and its other fields are unchanged

#### Scenario: Metadata frame is unchanged

- **WHEN** a client connects
- **THEN** the first frame is the connection metadata, without `server_timing`

### Requirement: Replies report the previous request's full cycle

From the second reply on a connection, `server_timing` SHALL contain `prev_total_ms`: the milliseconds from when the
server started waiting for the previous message on that connection until it finished sending that message's reply.
The first reply on a connection SHALL NOT contain it. Each connection keeps its own value.

#### Scenario: First reply has no previous cycle

- **WHEN** a client sends its first message after connecting
- **THEN** the reply's `server_timing` has `infer_ms` and no `prev_total_ms`

#### Scenario: Later replies report the previous cycle

- **WHEN** a client sends a second message on the same connection
- **THEN** the reply's `server_timing.prev_total_ms` is a non-negative number at least as large as the first reply's
  `server_timing.infer_ms`

#### Scenario: A new connection starts over

- **WHEN** a client reconnects and sends a message
- **THEN** the first reply on the new connection has no `prev_total_ms`

### Requirement: Inference replies report policy time

A successful inference reply SHALL contain `policy_timing.infer_ms`: the non-negative milliseconds spent in the
policy's inference call for that request. If the policy itself returns a `policy_timing` block, the server SHALL send
the policy's block unchanged. Failed inference replies and `ping`/`reset` replies SHALL NOT contain `policy_timing`.

#### Scenario: Successful inference reports policy time

- **WHEN** the policy returns actions for a request
- **THEN** the reply contains `policy_timing.infer_ms`, and it is not larger than `server_timing.infer_ms`

#### Scenario: Policy-supplied timing is kept

- **WHEN** the policy's result already contains `policy_timing`
- **THEN** the reply carries that `policy_timing` unchanged

#### Scenario: Failed inference has no policy time

- **WHEN** the policy raises during inference
- **THEN** the error reply has `server_timing` but no `policy_timing`
