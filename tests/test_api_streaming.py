import json
from interfaces.api import streaming


def test_sse_event_format():
    frame = streaming.sse_event("token", {"t": "hi"}).decode()
    assert frame.startswith("event: token\n")
    assert 'data: {"t": "hi"}' in frame
    assert frame.endswith("\n\n")


def test_parse_back():
    raw = streaming.sse_event("done", {"text": "x"}).decode()
    line = [l for l in raw.splitlines() if l.startswith("data: ")][0]
    assert json.loads(line[6:]) == {"text": "x"}


def test_stream_tokens_forwards_activity_frames_in_order():
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient
    app = FastAPI()

    @app.get("/s")
    async def s(request: Request):
        channel = streaming.ActivityChannel()

        def deltas():
            channel.emit({"phase": "thinking", "reasoning_chars": 42})
            yield "a"
            yield "b"
        return streaming.stream_tokens(deltas(), lambda: {"text": "ab"}, request, activity=channel)

    c = TestClient(app, raise_server_exceptions=False)
    with c.stream("GET", "/s") as r:
        body = "".join(r.iter_text())
    assert 'event: activity\ndata: {"phase": "thinking", "reasoning_chars": 42}' in body
    assert body.index("event: activity") < body.index("event: token")
    assert "event: done" in body


def test_activity_channel_emit_before_wiring_is_a_noop():
    streaming.ActivityChannel().emit({"phase": "thinking"})  # must not raise


def test_empty_output_error_names_the_reasoning_budget():
    msg = str(streaming.empty_output_error({"reasoning_chars": 26637}, 8192))
    assert "8192" in msg and "26,637" in msg and "reasoning" in msg
    assert "no text" in str(streaming.empty_output_error({}, 8192))


def test_stream_tokens_emits_error_when_on_done_raises():
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient
    app = FastAPI()

    @app.get("/s")
    async def s(request: Request):
        def boom():
            raise RuntimeError("save failed")
        return streaming.stream_tokens(iter(["a", "b"]), boom, request)

    c = TestClient(app, raise_server_exceptions=False)
    with c.stream("GET", "/s") as r:
        body = "".join(r.iter_text())
    assert "event: token" in body
    assert "event: error" in body and "save failed" in body
