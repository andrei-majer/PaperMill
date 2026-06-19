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
