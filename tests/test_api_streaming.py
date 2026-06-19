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
