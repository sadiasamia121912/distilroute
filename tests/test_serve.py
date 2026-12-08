"""Service tests with a fake router injected — no trained model, no key, no network."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from distilroute import serve, students


class FakeRouter(students.Router):
    name, kind = "fake_gold", "tfidf"
    classes = ["card_arrival", "exchange_rate", "top_up_failed"]

    def proba(self, text: str):
        p = np.array([0.7, 0.2, 0.1]) if "card" in text else np.array([0.1, 0.1, 0.8])
        return self.classes, p


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(students, "available", lambda: {"fake_gold": {"kind": "tfidf"}})
    monkeypatch.setattr(students, "load", lambda name: FakeRouter())
    monkeypatch.delenv("DISTILROUTE_MODEL", raising=False)
    serve._loaded.clear()
    serve._slots.clear()
    serve._monitors.clear()
    return TestClient(serve.app)


def test_route_returns_ranked_intents_and_latency(client):
    r = client.post("/route", json={"text": "my card never came"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "card_arrival"
    assert body["ranked"] == ["card_arrival", "exchange_rate", "top_up_failed"]
    assert body["confidence"] == pytest.approx(0.7)
    assert body["model"] == "fake_gold"
    assert body["calibrated"] is False
    assert body["latency_ms"] >= 0


def test_model_switch_and_listing(client):
    assert client.get("/models").json() == {"default": "fake_gold", "available": ["fake_gold"]}
    assert client.post("/route", json={"text": "top up", "model": "fake_gold"}).status_code == 200
    r = client.post("/route", json={"text": "top up", "model": "nope"})
    assert r.status_code == 404
    assert "nope" in r.json()["detail"]


def test_models_load_once_and_stay_resident(client):
    client.post("/route", json={"text": "a"})
    client.post("/route", json={"text": "b"})
    health = client.get("/health").json()
    assert health["ok"] is True and health["loaded"] == ["fake_gold"]


def test_confidence_is_calibrated_when_the_model_has_a_temperature(client, monkeypatch):
    class Calibrated(FakeRouter):
        temperature = 0.5  # sharpen: 0.7 -> 0.7^2 / (0.7^2 + 0.2^2 + 0.1^2)

    monkeypatch.setattr(students, "load", lambda name: Calibrated())
    body = client.post("/route", json={"text": "card"}).json()
    assert body["calibrated"] is True
    assert body["confidence"] == pytest.approx(0.49 / 0.54, rel=1e-3)
    assert body["ranked"][0] == "card_arrival"


def test_empty_text_rejected(client):
    assert client.post("/route", json={"text": ""}).status_code == 422


def test_no_models_is_a_clear_503(client, monkeypatch):
    monkeypatch.setattr(students, "available", lambda: {})
    r = client.post("/route", json={"text": "hello"})
    assert r.status_code == 503


def test_cpu_limit_follows_the_container_quota(monkeypatch):
    host = students.cpu_limit("max 100000")  # no quota: every CPU the process may run on
    assert host >= 1
    assert students.cpu_limit("100000 100000") == 1  # docker run --cpus=1
    assert students.cpu_limit("150000 100000") == min(host, 2)  # --cpus=1.5 rounds up
    assert students.cpu_limit("") == host  # no cgroup file (Windows, macOS)


def test_health_reports_the_concurrency_setup(client, monkeypatch):
    monkeypatch.delenv("DISTILROUTE_THREADS", raising=False)
    monkeypatch.delenv("DISTILROUTE_CONCURRENCY", raising=False)
    h = client.get("/health").json()
    assert h["threads_per_inference"] == 1
    assert h["concurrency"] == h["cpus"] == students.cpu_limit()
    monkeypatch.setenv("DISTILROUTE_THREADS", "2")
    monkeypatch.setenv("DISTILROUTE_CONCURRENCY", "1")
    h = client.get("/health").json()
    assert (h["threads_per_inference"], h["concurrency"]) == (2, 1)


def test_concurrent_inferences_are_capped_per_model(client, monkeypatch):
    monkeypatch.setenv("DISTILROUTE_CONCURRENCY", "1")
    import threading
    import time

    running, peak = [0], [0]
    lock = threading.Lock()

    class Slow(FakeRouter):
        def proba(self, text):
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.02)
            with lock:
                running[0] -= 1
            return super().proba(text)

    monkeypatch.setattr(students, "load", lambda name: Slow())
    threads = [
        threading.Thread(target=client.post, args=("/route",), kwargs={"json": {"text": "card"}})
        for _ in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1


def test_monitor_endpoint_reports_its_phase(client, monkeypatch):
    monkeypatch.setenv("DISTILROUTE_MONITOR_REFERENCE", "4")
    monkeypatch.setenv("DISTILROUTE_MONITOR_WINDOW", "2")
    assert client.get("/monitor").status_code == 404  # nothing routed yet
    for text in ["card", "top up", "card", "top up", "card"]:
        client.post("/route", json={"text": text})
    body = client.get("/monitor").json()
    assert body["model"] == "fake_gold" and body["reference"] == 4 and body["window"] == 1
    assert body["state"].startswith("filling the window")


def test_also_returns_a_second_request_from_another_sentence(client, monkeypatch):
    monkeypatch.setenv("DISTILROUTE_ALSO_THRESHOLD", "0.75")
    body = client.post("/route", json={"text": "My card never came. I need to top up."}).json()
    assert body["intent"] == "card_arrival"  # the whole message mentions a card
    assert body["also"] == ["top_up_failed"]  # the second sentence alone: 0.8 >= 0.75


def test_also_is_empty_below_the_threshold_and_for_one_sentence(client, monkeypatch):
    monkeypatch.setenv("DISTILROUTE_ALSO_THRESHOLD", "0.95")
    assert client.post("/route", json={"text": "My card never came. Top up?"}).json()["also"] == []
    monkeypatch.setenv("DISTILROUTE_ALSO_THRESHOLD", "0.5")
    assert client.post("/route", json={"text": "my card never came"}).json()["also"] == []


def test_teacher_is_not_routable_unless_switched_on(monkeypatch):
    listed = {"fake_gold": {"kind": "tfidf"}, students.TEACHER: {"kind": students.TEACHER}}
    monkeypatch.setattr(students, "available", lambda: listed)
    monkeypatch.setattr(students, "load", lambda name: FakeRouter())
    monkeypatch.delenv("DISTILROUTE_MODEL", raising=False)
    monkeypatch.delenv("DISTILROUTE_SERVE_TEACHER", raising=False)
    serve._loaded.clear()
    c = TestClient(serve.app)
    assert students.TEACHER not in c.get("/models").json()["available"]
    assert c.post("/route", json={"text": "x", "model": students.TEACHER}).status_code == 404
    monkeypatch.setenv("DISTILROUTE_SERVE_TEACHER", "1")
    assert students.TEACHER in c.get("/models").json()["available"]


def test_teacher_needs_a_non_empty_key(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(students, "ROOT", tmp_path)
    (tmp_path / ".env").write_text("GROQ_API_KEY=            # get one at console.groq.com\n")
    assert not students.teacher_key_set()
    (tmp_path / ".env").write_text("GROQ_API_KEY= gsk_abc\n")
    assert students.teacher_key_set()


@pytest.mark.parametrize("env, expected", [(None, "card_arrival"), ("0", "top_up_failed")])
def test_spell_corrector_runs_before_the_student_unless_turned_off(
    client, monkeypatch, env, expected
):
    from distilroute.spell import Corrector

    monkeypatch.setattr(serve.spell, "for_model", lambda path: Corrector(["my card is late"]))
    if env is None:
        monkeypatch.delenv("DISTILROUTE_SPELL", raising=False)
    else:
        monkeypatch.setenv("DISTILROUTE_SPELL", env)
    # FakeRouter only recognises "card": "crad" reaches it only after correction.
    assert client.post("/route", json={"text": "my crad is late"}).json()["intent"] == expected
    assert client.get("/health").json()["spell"] is (env is None)
