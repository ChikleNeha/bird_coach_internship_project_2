import json

import pytest
from fastapi.testclient import TestClient

from birdcoach.agent.providers.fake import TemplateProvider
from birdcoach.api.main import create_app
from birdcoach.config import Settings


@pytest.fixture(scope="module")
def client(have_artifacts):
    with TestClient(create_app(Settings(rate_limit_per_min=1000), TemplateProvider())) as c:
        yield c


def test_health_and_demo_page(client):
    h = client.get("/v1/health").json()
    assert h["status"] == "ok" and h["learners"] > 0
    assert client.get("/").status_code == 200


def test_session_stream_and_ws(client):
    u = client.get("/v1/learners").json()[0]["user_id"]
    r = client.post("/v1/sessions", json={"user_id": u})
    assert r.status_code == 200
    body = r.json()
    assert 1 <= len(body["targets"]) <= 5 and body["scene_title"] and body["steps"] >= 2
    from birdcoach.agent.scenes import SCENES

    assert body["scene_id"] in {*SCENES, "word_practice"}  # chosen from the learner's words, not always the cafe
    sid = body["session_id"]
    with client.stream("GET", f"/v1/tutor/{sid}/stream") as s:
        lines = [x for x in s.iter_lines() if x]
    assert "event: token" in lines and lines[-2] == "event: turn_end"
    end = json.loads(lines[-1][6:])
    assert end["critic"]["cefr_pass"] and end["latency_ms"]["first_token"] < 900
    with client.websocket_connect(f"/v1/tutor/{sid}") as ws:
        first = (body["lab_words"] or [None])[0]
        ws.send_json({"reply": f"I see the {first}" if body["scene_id"] == "word_practice" else "A coffee, please"})
        frames = []
        while True:
            m = ws.receive_json()
            frames.append(m)
            if m["type"] == "turn_end":
                break
    assert frames[-1]["feedback"] is not None  # the reply was graded against the first beat of whichever scene was planned
    if body["scene_id"] == "word_practice":
        assert frames[-1]["feedback"]["is_correct"] is True


def test_unknown_session_and_validation(client):
    assert client.get("/v1/tutor/nope/stream").status_code == 404
    assert client.post("/v1/sessions", json={"user_id": "x", "cefr_level": "Z9"}).status_code == 422
    assert client.post("/v1/sessions", json={"user_id": "x", "bogus": 1}).status_code == 422
    with client.websocket_connect("/v1/tutor/nope") as ws:
        assert ws.receive_json()["type"] == "error"


def test_cold_start_learner_gets_default_targets(client):
    r = client.post("/v1/sessions", json={"user_id": "totally_new", "cefr_level": "A1"}).json()
    assert r["cold_start"] and len(r["targets"]) > 0


def test_rate_limit(have_artifacts):
    with TestClient(create_app(Settings(rate_limit_per_min=2), TemplateProvider())) as c:
        codes = [c.post("/v1/sessions", json={"user_id": "spam", "cefr_level": "A1"}).status_code for _ in range(4)]
    assert codes[:2] == [200, 200] and 429 in codes
