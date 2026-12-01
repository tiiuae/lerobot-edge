# Tasks

## 1. Policy timing in inference replies

- [x] 1.1 In `_route_message`, time `self._policy.predict_action(**payload)` with `time.monotonic()` and add
      `policy_timing: {"infer_ms": …}` to successful inference replies unless the policy's result already has a
      `policy_timing`. Verify with new tests in `tests/deployment/test_websocket_policy_server.py`: the reply has a
      non-negative `policy_timing.infer_ms`; a policy that returns its own `policy_timing` keeps it; a policy that
      raises gives an error reply without `policy_timing`.
- [x] 1.2 Update `test_flat_infer_message_is_wrapped_as_one_example` to pop and check `policy_timing` before it
      compares the rest of the reply exactly. Verify that `uv run pytest -q tests/deployment` passes and that
      no other assertion changed in `git diff tests/`.

## 2. Server timing on every reply

- [x] 2.1 In `_handler`, take `cycle_start` before `recv`, take `route_start` after `unpackb`, add
      `server_timing: {"infer_ms": …}` to the reply, add `prev_total_ms` from the second reply on, and store this
      cycle's total after `send`. Keep the value per connection. Verify with a test that drives `_handler` with a
      fake websocket (three messages, then `ConnectionClosed`) through `asyncio.run`: the first frame is the metadata
      without `server_timing`; reply 1 has `infer_ms` and no `prev_total_ms`; replies 2 and 3 have
      `prev_total_ms ≥` the previous reply's `infer_ms`; ping, reset and error replies carry `server_timing`.
- [x] 2.2 Add a test that a second `_handler` call (a new connection) starts without `prev_total_ms`. Verify that it
      passes.
- [x] 2.3 Document `server_timing` and `policy_timing` in `deployment/DEPLOYMENT.md` "Server → client": what each
      window covers, that `prev_total_ms` includes the client's gap between requests, and that `--debug_dir` inflates
      `policy_timing`. Verify that the example dict there matches a real reply from 3.2.

## 3. Checks and evidence

- [x] 3.1 Reproduce `ci.yml` locally: `uv run ruff check deployment tests/deployment`,
      `uv run ruff format --check deployment`, `uv run mypy deployment`, the ratchet
      (`OWNED_PATHS="deployment" RATCHET_RULES=both uv run python .dev-standard/ratchet.py`),
      `uv run pytest -q tests/deployment --cov=deployment`, and `diff-cover` against `origin/main` at ≥ 80 %. Verify
      that all of them pass, or that any failure also fails on `main`.
- [ ] 3.2 Hardware evidence (runs on the robot's inference host): start `server_policy.py` with a real checkpoint and
      send a few requests from the robot client (or the openpi client). Verify that the replies show `server_timing`
      and `policy_timing`, that the actions are unchanged, and that `policy_timing.infer_ms ≤ server_timing.infer_ms`.
      Attach the log to the PR.
