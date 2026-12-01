# Proposal

## Why

The robot client gets no timing from the lerobot-edge policy server. It can measure the round trip, but it cannot
see how much of that time is spent in the model and how much on the network and serialisation. Without that split we
cannot size `rtc_inference_delay`, compare checkpoints on the robot, or tell a slow GPU from a slow link.
trossen-webapp's own inference server already sends this split as openpi's `server_timing` / `policy_timing` blocks.
lerobot-edge should send the same fields so one client reads both servers.

## What Changes

- Every msgpack reply to a client message (inference, `ping`, `reset` and error replies) gains
  `server_timing: {"infer_ms": float}`: how long the server took to handle that message.
- From the second reply on a connection, `server_timing` also carries `prev_total_ms`: the previous request's
  full cycle on the server, from when the server started waiting for it until its reply was sent. This is the same
  meaning as in openpi and trossen-webapp.
- Successful inference replies gain `policy_timing: {"infer_ms": float}`: the time spent in the policy's
  `predict_action` call.
- All existing fields stay as they are. The connection metadata and the plain-text traceback frame do not change.
  The change only adds fields, so it is not breaking.
- `deployment/DEPLOYMENT.md` "Server → client" documents the new fields.

## Capabilities

### New Capabilities

- `policy-server-timing`: timing information the policy server reports to the client in each reply.

### Modified Capabilities

None. `openspec/specs/` has no specs yet.

## Impact

- Code: `deployment/model_server/tools/websocket_policy_server.py` (the reply loop and the inference route).
  `deployment/model_server/server_policy.py` does not change.
- Tests: new cases in `tests/deployment/test_websocket_policy_server.py`. One existing test,
  `test_flat_infer_message_is_wrapped_as_one_example`, compares the whole inference reply, so it will also check the
  new `policy_timing` key. Its other assertions stay as they are.
- Clients: an openpi-style client already reads these fields. Clients that ignore unknown keys are not affected.
- Dependencies: none (the standard library's `time.monotonic`).
- Hardware: runs on the robot's inference host. The reply has two small extra dicts, and timing adds microseconds per
  request. A real-robot run is evidence for the PR (see tasks).
