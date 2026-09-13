import time
from interfaces.api import jobs


def test_job_runs_and_reports_progress():
    def work(progress_callback=None):
        progress_callback(1, 2, "half"); progress_callback(2, 2, "done")
        return {"ok": True}
    jid = jobs.submit(work)
    for _ in range(50):
        snap = jobs.get(jid)
        if snap["status"] == "done":
            break
        time.sleep(0.02)
    assert snap["status"] == "done"
    assert snap["result"] == {"ok": True}
    assert snap["progress"]["current"] == 2


def test_cancel_queued_then_running(monkeypatch):
    import threading
    gate = threading.Event()
    def work(progress_callback=None):
        gate.wait(2)
        return {}
    # Fill the pool so the next job stays queued
    jobs.submit(work)
    jid = jobs.submit(work)              # likely queued behind the first if pool size 1 in tests
    status = jobs.cancel(jid)
    assert status in ("cancelled", "running")  # queued→cancelled; if it started, running
    gate.set()


def test_cancel_wakes_a_subscriber_blocked_on_the_sse_stream(monkeypatch):
    """cancel() must publish, or a subscriber already blocked in gen()'s
    `await q.get()` hangs forever — the status flip alone is invisible to it.

    Cancel goes through the real DELETE route (not jobs.cancel() called directly
    from the test thread) so it runs on the same event loop as the SSE stream,
    matching production — calling cancel() cross-thread would race the queue's
    waiter future and prove nothing about the fix.
    """
    import threading
    jid = "test-cancel-" + str(time.time())
    jobs._JOBS[jid] = {"id": jid, "status": "queued", "result": None, "error": None,
                       "progress": {"current": 0, "total": 0, "message": ""},
                       "created_at": time.time()}
    jobs._SUBSCRIBERS[jid] = []
    jobs._PUSHES[jid] = True  # emulate a real request (submitted with a running loop)

    with _client(monkeypatch) as c:
        result = {}
        t = threading.Thread(target=lambda: result.update(events=_events(c, jid, H)))
        t.start()
        time.sleep(0.1)  # let the stream register its subscriber before cancelling
        resp = c.delete(f"/api/jobs/{jid}", headers=H)
        assert resp.status_code == 200
        t.join(timeout=2)
        assert not t.is_alive(), "SSE stream hung after cancel()"
        assert result["events"][-1][0] == "error"


def _events(client, jid, headers):
    """Read one SSE stream to completion, returning (event, raw data) pairs."""
    out = []
    with client.stream("GET", f"/api/jobs/{jid}/events", headers=headers) as r:
        name = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                out.append((name, line.split(":", 1)[1].strip()))
    return out


def _client(monkeypatch):
    from fastapi.testclient import TestClient
    import config
    from interfaces.api.app import create_app
    monkeypatch.setattr(config, "API_TOKEN", "t0ken")
    return TestClient(create_app())


H = {"X-API-Token": "t0ken"}


def _finished_job(result):
    """A job dict in its terminal state, registered directly — no worker, no
    real endpoint, so the test can't kick off actual ingestion."""
    jid = "test-" + str(time.time())
    jobs._JOBS[jid] = {"id": jid, "status": "done", "result": result, "error": None,
                       "progress": {"current": 2, "total": 2, "message": ""},
                       "created_at": time.time(), "finished_at": time.time()}
    jobs._SUBSCRIBERS[jid] = []
    jobs._PUSHES[jid] = True
    return jid


def test_two_subscribers_each_see_the_terminal_event(monkeypatch):
    """The old shared queue let one stream consume the 'done' and strand the other."""
    jid = _finished_job({"ok": True})
    with _client(monkeypatch) as c:
        first = _events(c, jid, H)
        second = _events(c, jid, H)
    assert [e for e, _ in first][-1] == "done"
    assert [e for e, _ in second][-1] == "done", "second subscriber was stranded"


def test_events_replay_terminal_result_to_a_late_subscriber(monkeypatch):
    jid = _finished_job({"n": 1})
    with _client(monkeypatch) as c:
        evs = _events(c, jid, H)
    kind, data = evs[-1]
    assert kind == "done"
    assert '"n":1' in data.replace(" ", "")


def test_events_reports_a_failed_job_as_error(monkeypatch):
    jid = _finished_job(None)
    jobs._JOBS[jid].update(status="error", error="boom")
    with _client(monkeypatch) as c:
        evs = _events(c, jid, H)
    assert evs[-1][0] == "error"
    assert "boom" in evs[-1][1]
