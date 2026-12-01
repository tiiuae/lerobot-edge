import asyncio
import time

import pytest

pytest.importorskip("websockets", reason="websockets is required (see deployment/DEPLOYMENT.md)")
pytest.importorskip("msgpack", reason="msgpack is required (see deployment/DEPLOYMENT.md)")

import msgpack
import websockets

from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer


class _RecordingPolicy:
    def __init__(self) -> None:
        self.calls = []
        self.reset_count = 0

    def predict_action(self, **kwargs: object) -> dict:
        self.calls.append(kwargs)
        return {"actions": [[0.0]]}

    def reset(self) -> None:
        self.reset_count += 1


@pytest.mark.parametrize("msg", [["not", "a", "dict"], "infer", None, b"raw", 7])
def test_non_dict_message_returns_error_instead_of_raising(msg: object) -> None:
    policy = _RecordingPolicy()
    server = WebsocketPolicyServer(policy)

    response = server._route_message(msg)

    assert response == {
        "status": "error",
        "ok": False,
        "type": "inference_result",
        "request_id": "default",
        "error": {"message": "Payload must be a dict", "payload_type": str(type(msg))},
    }
    assert policy.calls == []


def test_flat_infer_message_is_wrapped_as_one_example() -> None:
    policy = _RecordingPolicy()
    server = WebsocketPolicyServer(policy)

    message = {"type": "infer", "request_id": "r1", "state": [1.0], "prompt": "task"}

    response = server._route_message(message)

    assert policy.calls == [{"examples": [{"state": [1.0], "prompt": "task"}]}]
    policy_timing = response.pop("policy_timing")
    assert set(policy_timing) == {"infer_ms"}
    assert policy_timing["infer_ms"] >= 0
    assert response == {
        "status": "ok",
        "ok": True,
        "type": "inference_result",
        "request_id": "r1",
        "actions": [[0.0]],
    }


class _SlowPolicy:
    """Takes a known minimum time per call, so timing assertions have a lower bound."""

    sleep_s = 0.01

    def predict_action(self, **kwargs: object) -> dict:
        time.sleep(self.sleep_s)
        if kwargs["examples"][0].get("fail"):
            raise RuntimeError("policy failed")
        return {"actions": [[0.0]]}

    def reset(self) -> None:
        pass


class _SelfTimingPolicy:
    def predict_action(self, **kwargs: object) -> dict:
        return {"actions": [[0.0]], "policy_timing": {"infer_ms": 123.0}}


def test_infer_reply_reports_policy_time() -> None:
    server = WebsocketPolicyServer(_SlowPolicy())

    response = server._route_message({"type": "infer", "request_id": "r1", "state": [1.0]})

    assert set(response["policy_timing"]) == {"infer_ms"}
    assert response["policy_timing"]["infer_ms"] >= _SlowPolicy.sleep_s * 1000


def test_policy_supplied_timing_is_kept() -> None:
    server = WebsocketPolicyServer(_SelfTimingPolicy())

    response = server._route_message({"type": "infer", "state": [1.0]})

    assert response["policy_timing"] == {"infer_ms": 123.0}


def test_failed_infer_reply_has_no_policy_time() -> None:
    server = WebsocketPolicyServer(_SlowPolicy())

    response = server._route_message({"type": "infer", "fail": True})

    assert response["ok"] is False
    assert response["error"] == {"message": "policy failed"}
    assert "policy_timing" not in response


def test_message_without_type_is_an_infer_request() -> None:
    policy = _RecordingPolicy()
    server = WebsocketPolicyServer(policy)

    response = server._route_message({"state": [1.0]})

    assert policy.calls == [{"examples": [{"state": [1.0]}]}]
    assert response["request_id"] == "default"
    assert response["ok"] is True


def test_ping_reset_and_unknown_types_still_route() -> None:
    policy = _RecordingPolicy()
    server = WebsocketPolicyServer(policy)

    assert server._route_message({"type": "ping", "request_id": "p"}) == {
        "status": "ok",
        "ok": True,
        "type": "ping",
        "request_id": "p",
    }
    assert server._route_message({"type": "reset"})["ok"] is True
    assert policy.reset_count == 1
    unknown = server._route_message({"type": "bogus"})
    assert unknown["ok"] is False
    assert unknown["error"] == {"message": "Unsupported message type 'bogus'"}


class _FakeWebsocket:
    """Feeds `_handler` packed messages, records what it sends, then closes like a client would."""

    remote_address = ("client", 0)

    def __init__(self, messages: list[dict]) -> None:
        self._incoming = [msgpack.packb(m) for m in messages]
        self.sent: list[object] = []

    async def recv(self) -> bytes:
        if not self._incoming:
            raise websockets.ConnectionClosed(None, None)
        return self._incoming.pop(0)

    async def send(self, data: bytes) -> None:
        self.sent.append(msgpack.unpackb(data))


def _serve_connection(server: WebsocketPolicyServer, messages: list[dict]) -> list[object]:
    websocket = _FakeWebsocket(messages)
    asyncio.run(server._handler(websocket))
    return websocket.sent


def test_handler_adds_server_timing_to_every_reply() -> None:
    server = WebsocketPolicyServer(_SlowPolicy(), metadata={"env": "test"})

    sent = _serve_connection(
        server,
        [
            {"type": "infer", "request_id": "r1", "state": [1.0]},
            {"type": "ping", "request_id": "p"},
            {"type": "reset", "request_id": "z"},
            {"type": "bogus", "request_id": "u"},
            {"type": "infer", "request_id": "f", "fail": True},
        ],
    )

    assert sent[0] == {"env": "test"}
    replies = sent[1:]
    assert [r["request_id"] for r in replies] == ["r1", "p", "z", "u", "f"]
    assert [r["ok"] for r in replies] == [True, True, True, False, False]
    for reply in replies:
        assert reply["server_timing"]["infer_ms"] >= 0
    infer, ping, reset, unknown, failed = replies
    server_timing, policy_timing = infer.pop("server_timing"), infer.pop("policy_timing")
    assert set(server_timing) == {"infer_ms"}
    assert policy_timing["infer_ms"] >= _SlowPolicy.sleep_s * 1000
    assert server_timing["infer_ms"] >= policy_timing["infer_ms"]
    assert infer == {
        "status": "ok",
        "ok": True,
        "type": "inference_result",
        "request_id": "r1",
        "actions": [[0.0]],
    }
    for reply in (ping, reset, unknown, failed):
        assert "policy_timing" not in reply
    assert failed["error"] == {"message": "policy failed"}


def test_handler_reports_previous_cycle_from_second_reply() -> None:
    server = WebsocketPolicyServer(_SlowPolicy())

    sent = _serve_connection(server, [{"state": [1.0]}, {"state": [2.0]}, {"type": "ping"}])

    first, second, third = sent[1:]
    assert set(first["server_timing"]) == {"infer_ms"}
    assert set(second["server_timing"]) == {"infer_ms", "prev_total_ms"}
    assert set(third["server_timing"]) == {"infer_ms", "prev_total_ms"}
    assert second["server_timing"]["prev_total_ms"] >= first["server_timing"]["infer_ms"]
    assert third["server_timing"]["prev_total_ms"] >= second["server_timing"]["infer_ms"]
    assert second["server_timing"]["prev_total_ms"] >= _SlowPolicy.sleep_s * 1000


def test_new_connection_starts_without_previous_cycle() -> None:
    server = WebsocketPolicyServer(_SlowPolicy())

    _serve_connection(server, [{"state": [1.0]}, {"state": [2.0]}])
    sent = _serve_connection(server, [{"state": [3.0]}])

    assert set(sent[1]["server_timing"]) == {"infer_ms"}
