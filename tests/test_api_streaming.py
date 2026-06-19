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
