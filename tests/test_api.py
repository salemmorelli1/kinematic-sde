import pytest
from fastapi.testclient import TestClient

from kinematic_sde.api import app
from kinematic_sde.config import CAL_SEEDS, STEPS

client = TestClient(app)


def test_website_and_report():
    assert client.get("/healthz").json() == {"status": "ok"}
    assert "Kinematic" in client.get("/").text
    assert client.get("/assets/app.js").is_success
    data = client.get("/api/benchmark").json()
    assert data["trials"] == 50
    assert 0 <= data["results"]["gap_only"]["split90"]["mean"] <= 1


@pytest.mark.parametrize(
    "url", ["/api/runs/other", "/api/runs/outage?seed=-1", f"/api/runs/load?seed={CAL_SEEDS.start}"]
)
def test_bad_requests(url):
    assert client.get(url).status_code == 422


def test_http_and_ws_replay_agree():
    data = client.get("/api/runs/outage").json()
    assert len(data["frames"]) == STEPS + 1
    for f in data["frames"]:
        assert len(f["particles"]) == 64
        assert 0 < f["split90"] <= f["split95"]
        assert (f["current"] is None) == f["gap"]
        if f["gap"]:
            assert f["count"] == 0
    with client.websocket_connect(f"/ws/outage?start={STEPS - 2}&speed=100") as sock:
        for frame in data["frames"][-3:]:
            assert sock.receive_json() == frame
