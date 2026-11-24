import pytest

from macro import integrations as it


@pytest.mark.parametrize("payload,expected", [
    ({"status": "ok"}, True), ({"status": "healthy"}, True), ({"status": "unhealthy"}, False),
    ({"status": "error"}, False), ({"status": "ready_for_server"}, False),
    ({"success": True}, True), ({"success": False, "status": "ok"}, False),
    ({"data": 1}, True), (None, False), ([1], True),
])
def test_is_ok(payload, expected):
    assert it.is_ok(payload) is expected


def test_call_success():
    res = it.call("n8n", lambda: {"status": "ok"})
    assert res.ok and not res.used_fallback and res.error is None


def test_call_exception_uses_fallback_and_hides_message():
    def boom():
        raise ConnectionError("https://host/?token=SECRET")

    res = it.call("airbyte", boom, fallback=lambda: "direct")
    assert res.ok and res.used_fallback and res.value == "direct"
    assert res.error == "ConnectionError" and "SECRET" not in repr(res)


def test_call_failed_status_uses_fallback():
    res = it.call("airbyte", lambda: {"success": False}, fallback=lambda: [1, 2])
    assert res.ok and res.used_fallback and res.value == [1, 2]


def test_call_without_fallback_never_raises():
    res = it.call("grafana", lambda: 1 / 0)
    assert not res.ok and res.error == "ZeroDivisionError" and not res.used_fallback


def test_call_fallback_failure_is_contained():
    res = it.call("elastic", lambda: 1 / 0, fallback=lambda: [][1])
    assert not res.ok and res.used_fallback and "IndexError" in res.error


def test_health_isolates_failing_tools():
    class Client:
        def __init__(self, status):
            self.status = status

        def check_health(self):
            return {"status": self.status, "url": "https://x/?key=SECRET"}

    def loader(tool):
        if tool == "airbyte":
            raise ImportError("no module")
        return Client("error" if tool == "sim" else "ok")

    out = it.health(loader)
    assert set(out) == set(it.TOOLS) and len(out) == 7
    assert out["n8n"] == {"ok": True, "status": "ok", "error": None}
    assert out["airbyte"]["ok"] is False and out["airbyte"]["error"] == "ImportError"
    assert out["sim"]["ok"] is False and out["sim"]["status"] == "error"
    assert "SECRET" not in repr(out)
