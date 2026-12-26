import os
import sys

import pytest
from flask import Flask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEBAPP = os.path.join(ROOT, "webapp")
if WEBAPP not in sys.path:
    sys.path.append(WEBAPP)

from rule_agent_api import rule_agent_bp  # noqa: E402
import rule_agent_api  # noqa: E402


class _FakeCache:
    def stats(self):
        return {
            "configured_voice_id": "builtin:Aaron Dreschner",
            "active_voice_id": "builtin:Aaron Dreschner",
            "entries": 628,
        }


class _FakePS:
    @staticmethod
    def get_runtime_cache():
        return _FakeCache()

    @staticmethod
    def default_voice_id(fallback):
        return f"builtin:{fallback}"


class _FakeEngine:
    SPEAKERS = ["Aaron Dreschner", "Other Voice"]
    ps = _FakePS()

    def __init__(self):
        self.calls = []

    def RuleBasedApproachForResponseGeneration(
            self, message, conversation_history=None,
            conversation_state=None, hotel_context=None, language="auto",
            speaker=None):
        self.calls.append({
            "message": message,
            "conversation_history": list(conversation_history or []),
            "conversation_state": dict(conversation_state or {}),
            "hotel_context": dict(hotel_context or {}),
            "language": language,
            "speaker": speaker,
        })
        previous = conversation_state or {}
        turn = int(previous.get("turn_number", 0)) + 1
        if message == "hello":
            text, intent, missing = "Hello from the hotel.", "greeting", []
        elif message == "book a room":
            text, intent, missing = "Please share your dates.", "new_booking", [
                "check_in_date"]
        else:
            text, intent, missing = "I can help with that.", "other", []
        return {
            "response_text": text,
            "intent": intent,
            "sub_intent": "test",
            "language": language,
            "speech": {
                "text": text,
                "language": language,
                "prebuilt": True,
                "pcm_url": "/speech/" + ("a" * 64) + ".pcm",
            },
            "extracted_slots": {},
            "missing_slots": missing,
            "next_action": intent,
            "requires_backend": False,
            "requires_human": False,
            "should_hangup": False,
            "updated_state": {
                "turn_number": turn,
                "current_intent": intent,
                "pending_intent": intent if missing else None,
                "pending_slots": missing,
                "language": language,
                "slots": {},
            },
        }


@pytest.fixture()
def client(monkeypatch):
    engine = _FakeEngine()
    monkeypatch.setattr(rule_agent_api, "_engine", lambda: engine)
    app = Flask(__name__)
    app.register_blueprint(rule_agent_bp)
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client, engine


def test_session_start_and_say_preserve_conversation_state(client):
    test_client, engine = client
    started = test_client.post(
        "/hotel-agent/session/start", json={"language": "hinglish"})
    assert started.status_code == 200
    start_data = started.get_json()
    sid = start_data["session_id"]
    assert start_data["speaker"] == "Aaron Dreschner"
    assert start_data["greeting"]["intent"] == "greeting"
    assert engine.calls[0]["message"] == "hello"
    assert engine.calls[0]["language"] == "hinglish"

    said = test_client.post(
        f"/hotel-agent/session/{sid}/say",
        json={"message": "book a room", "language": "en"})
    assert said.status_code == 200
    data = said.get_json()
    assert data["intent"] == "new_booking"
    assert data["reply_text"] == "Please share your dates."
    assert data["missing_slots"] == ["check_in_date"]
    assert data["state"]["pending_slots"] == ["check_in_date"]
    assert data["speech"]["prebuilt"] is True
    second_call = engine.calls[1]
    assert second_call["message"] == "book a room"
    assert second_call["conversation_state"]["current_intent"] == "greeting"
    assert second_call["conversation_state"]["turn_number"] == 1
    assert len(second_call["conversation_history"]) == 1
    assert second_call["hotel_context"] == {"hotel_name": "the hotel"}

    followup = test_client.post(
        f"/hotel-agent/session/{sid}/say",
        json={"message": "tomorrow", "language": "en"})
    assert followup.status_code == 200
    third_call = engine.calls[2]
    assert third_call["conversation_state"]["pending_intent"] == "new_booking"
    assert third_call["conversation_state"]["turn_number"] == 2
    assert len(third_call["conversation_history"]) == 3


def test_session_validation_and_end(client):
    test_client, _ = client
    assert test_client.post(
        "/hotel-agent/session/missing/say",
        json={"message": "hello"}).status_code == 404
    started = test_client.post("/hotel-agent/session/start", json={})
    sid = started.get_json()["session_id"]
    assert test_client.post(
        f"/hotel-agent/session/{sid}/say", json={"message": "  "}
    ).status_code == 400
    assert test_client.post(
        f"/hotel-agent/session/{sid}/say",
        json={"message": "hello", "language": "unknown"}
    ).get_json()["language"] == "en"
    assert test_client.delete(
        f"/hotel-agent/session/{sid}").status_code == 200
    assert test_client.post(
        f"/hotel-agent/session/{sid}/say", json={"message": "hello"}
    ).status_code == 404
