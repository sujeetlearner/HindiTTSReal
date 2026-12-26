import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from intent import hotel_multi_intent as MI  # noqa: E402


def make_rule(intent, triggers, required_slots=(), next_action=None,
              responses=None, requires_backend=True, requires_human=False):
    return {
        "intent": intent,
        "category": intent,
        "triggers": tuple(triggers),
        "required_slots": tuple(required_slots),
        "responses": responses or {"en": [f"{intent} response."]},
        "next_action": next_action or f"action_{intent}",
        "requires_backend": requires_backend,
        "requires_human": requires_human,
    }


RULES = [
    make_rule(
        "new_booking", ["book a deluxe room", "book a room", "reserve a room"],
        ["check_in_date", "check_out_date", "guest_count", "room_type"]),
    make_rule(
        "airport_transfer", ["airport pickup", "airport drop", "airport taxi"],
        ["origin", "ride_datetime", "passenger_count"]),
    make_rule(
        "housekeeping_request", ["clean my room", "clean the room"],
        ["room_number", "issue"]),
    make_rule(
        "maintenance_request", ["fix the ac", "ac is not working"],
        ["room_number", "issue"]),
    make_rule(
        "cancel_reservation", ["cancel my booking", "cancel the reservation"],
        ["reservation_reference"]),
    make_rule(
        "modify_reservation", ["change my checkout date", "change my booking"],
        ["reservation_reference", "requested_change"]),
    make_rule(
        "emergency", ["fire", "emergency", "ambulance"],
        [], next_action="alert_staff_and_emergency_services"),
    make_rule(
        "location_and_transport", ["taxi", "transport"],
        [], next_action="provide_verified_location_or_transport"),
]


def match_clause(text):
    normalized = MI.normalize(text)
    best = None
    best_length = 0
    for rule in RULES:
        for trigger in rule["triggers"]:
            trigger_norm = MI.normalize(trigger)
            if f" {trigger_norm} " in f" {normalized} ":
                length = len(trigger_norm)
                if length > best_length:
                    best = {
                        "rule": rule,
                        "intent": rule["intent"],
                        "match_type": "phrase",
                        "matched_trigger": trigger,
                    }
                    best_length = length
    return best


def make_pipeline():
    return MI.MultiIntentPipeline(RULES, match_clause)


def make_state(plan):
    return {
        "tasks": plan["tasks"],
        "active_task_id": plan.get("active_task_id")
        or plan.get("primary_task_id"),
    }


def test_markers_and_clause_split():
    assert MI.has_multi_intent_markers(
        "Book a room and arrange airport pickup")
    assert not MI.has_multi_intent_markers("Book a room for two people")
    clauses = MI.split_clauses(
        "Book a Deluxe room for two people and arrange airport pickup.")
    assert clauses == [
        "Book a Deluxe room for two people", "arrange airport pickup"]


def test_two_intents_are_planned_independently():
    pipeline = make_pipeline()
    query = "Book a Deluxe room for two people and arrange airport pickup."
    plan = pipeline.plan(query)
    assert plan["status"] == "needs_slots"
    assert plan["task_count"] == 2
    assert plan["should_use"] is True
    by_intent = {task["intent"]: task for task in plan["tasks"]}
    booking = by_intent["new_booking"]
    transfer = by_intent["airport_transfer"]
    assert booking["slots"]["room_type"] == "Deluxe"
    assert booking["slots"]["guest_count"] == 2
    assert set(booking["missing_slots"]) == {"check_in_date", "check_out_date"}
    assert transfer["slots"]["origin"] == "airport"
    assert transfer["slots"]["passenger_count"] == 2
    assert transfer["missing_slots"] == ["ride_datetime"]
    assert "I can help with both requests." in plan["response_text"]


def test_single_intent_with_details_does_not_trigger_multi_path():
    pipeline = make_pipeline()
    query = "Book a room for two adults and one child."
    plan = pipeline.plan(query)
    assert plan["task_count"] == 1
    assert plan["should_use"] is False
    booking = plan["tasks"][0]
    assert booking["intent"] == "new_booking"
    assert booking["slots"]["guest_count"] == 3


def test_negated_cancel_is_skipped_and_modify_remains_active():
    pipeline = make_pipeline()
    query = "Don't cancel my booking. Just change my checkout date."
    plan = pipeline.plan(query)
    assert plan["should_use"] is True
    by_intent = {task["intent"]: task for task in plan["tasks"]}
    assert by_intent["cancel_reservation"]["polarity"] == "negative"
    assert by_intent["cancel_reservation"]["status"] == "skipped"
    assert by_intent["modify_reservation"]["status"] == "needs_slots"
    assert plan["active_task_count"] == 1
    assert plan["primary_task_id"] == by_intent[
        "modify_reservation"]["task_id"]
    assert "cancel reservation response" not in plan["response_text"]


def test_emergency_priority_defers_other_tasks():
    pipeline = make_pipeline()
    query = "Fire in my room and book a taxi."
    plan = pipeline.plan(query)
    assert plan["status"] == "emergency"
    by_intent = {task["intent"]: task for task in plan["tasks"]}
    assert by_intent["emergency"]["status"] == "ready_for_backend"
    assert by_intent["location_and_transport"]["status"] == "deferred"
    assert plan["primary_task_id"] == by_intent["emergency"]["task_id"]
    assert "emergency response." in plan["response_text"]
    assert MI.DEFER_TEXT["en"] in plan["response_text"]


def test_evidence_validation_and_classifier_disagreement():
    class FakeClassifier:
        def __init__(self, predicted_intent):
            self.predicted_intent = predicted_intent

        def predict(self, text):
            return {
                "status": "matched",
                "intent": self.predicted_intent,
                "score": 0.9,
                "alternatives": [
                    {"intent": self.predicted_intent, "score": 0.9}]}

    rules = RULES
    query = "Book a Deluxe room for two and arrange airport pickup."
    extraction = {
        "status": "ok",
        "source": "ollama",
        "tasks": [
            {
                "local_id": "T1",
                "evidence": "Book a Deluxe room for two",
                "intent": "new_booking",
                "polarity": "positive",
                "slots": {"room_type": "Deluxe", "guest_count": 2},
                "depends_on": [],
            },
            {
                "local_id": "T2",
                "evidence": "arrange airport pickup",
                "intent": "airport_transfer",
                "polarity": "positive",
                "slots": {},
                "depends_on": [],
            },
        ],
    }
    planner = MI.MultiIntentPlanner(rules)
    plan = planner.plan(query, extraction)
    assert plan["status"] == "needs_slots"
    assert plan["source"] == "ollama"
    assert plan["task_count"] == 2

    bad_evidence = {
        "status": "ok",
        "source": "ollama",
        "tasks": [{
            "local_id": "T1",
            "evidence": "book a room tomorrow",
            "intent": "new_booking",
            "polarity": "positive",
            "slots": {},
            "depends_on": [],
        }],
    }
    bad_plan = planner.plan(query, bad_evidence)
    assert bad_plan["status"] == "needs_clarification"
    assert "evidence_not_in_query" in bad_plan["tasks"][0]["errors"]

    disagreeing = MI.MultiIntentPlanner(
        rules, intent_classifier=FakeClassifier("cancel_reservation"))
    disagree_plan = disagreeing.plan(query, extraction)
    assert disagree_plan["status"] == "needs_clarification"
    assert any(
        "classifier_disagrees" in task["errors"]
        for task in disagree_plan["tasks"])


def test_dependency_waits_for_unfinished_task():
    query = "Book a room and arrange airport pickup."
    extraction = {
        "status": "ok",
        "source": "ollama",
        "tasks": [
            {
                "local_id": "T1",
                "evidence": "Book a room",
                "intent": "new_booking",
                "polarity": "positive",
                "slots": {},
                "depends_on": [],
            },
            {
                "local_id": "T2",
                "evidence": "arrange airport pickup",
                "intent": "airport_transfer",
                "polarity": "positive",
                "slots": {
                    "origin": "airport",
                    "ride_datetime": "today 6 pm",
                    "passenger_count": 2,
                },
                "depends_on": ["T1"],
            },
        ],
    }
    planner = MI.MultiIntentPlanner(RULES)
    plan = planner.plan(query, extraction)
    by_id = {task["task_id"]: task for task in plan["tasks"]}
    assert by_id["T1"]["status"] == "needs_slots"
    assert by_id["T2"]["status"] == "waiting_dependency"
    assert plan["status"] == "needs_slots"


def test_missing_slots_owned_per_task_and_followup_fills_active_task():
    pipeline = make_pipeline()
    plan = pipeline.plan(
        "Book a room for two people and arrange airport pickup.")
    state = make_state(plan)
    booking = next(
        task for task in plan["tasks"] if task["intent"] == "new_booking")
    transfer = next(
        task for task in plan["tasks"] if task["intent"] == "airport_transfer")
    assert booking["missing_slots"] == [
        "check_in_date", "check_out_date", "room_type"]
    assert transfer["missing_slots"] == ["ride_datetime"]
    assert "check_in_date" not in transfer["slots"]

    continuation = pipeline.continue_tasks(
        "December 20 to December 22", conversation_state=state)
    assert continuation is not None
    updated_booking = next(
        task for task in continuation["tasks"]
        if task["intent"] == "new_booking")
    updated_transfer = next(
        task for task in continuation["tasks"]
        if task["intent"] == "airport_transfer")
    assert updated_booking["slots"]["check_in_date"] == "December 20"
    assert updated_booking["slots"]["check_out_date"] == "December 22"
    assert updated_booking["missing_slots"] == ["room_type"]
    assert "check_in_date" not in updated_transfer["slots"]

    final = pipeline.continue_tasks(
        "Deluxe room", conversation_state=make_state(continuation))
    assert final is not None
    final_booking = next(
        task for task in final["tasks"] if task["intent"] == "new_booking")
    assert final_booking["status"] == "ready_for_backend"
    assert final_booking["missing_slots"] == []
    assert final_booking["slots"]["room_type"] == "Deluxe"


def test_negation_does_not_skip_absence_complaints():
    assert not MI._looks_negated(
        "There is no hot water", "maintenance_request", "phrase",
        "no hot water")
    assert not MI._looks_negated(
        "I have no towels", "housekeeping_request", "semantic_similarity")
    assert not MI._looks_negated(
        "The AC is not working", "maintenance_request", "phrase",
        "not working")
    assert MI._looks_negated(
        "Don't cancel my booking", "cancel_reservation",
        "trained_classifier")
    assert MI._looks_negated(
        "Don't cancel my booking", "cancel_reservation", "phrase_negated")
    assert MI._looks_negated(
        "No, clean my room", "housekeeping_request", "phrase",
        "clean my room")


def test_continuation_preserves_issue_and_propagates_room_number():
    pipeline = make_pipeline()
    plan = pipeline.plan("Please clean my room and fix the AC")
    by_intent = {task["intent"]: task for task in plan["tasks"]}
    assert by_intent["housekeeping_request"]["slots"]["issue"]
    assert by_intent["maintenance_request"]["slots"].get("issue")

    continuation = pipeline.continue_tasks(
        "Room 204", conversation_state=make_state(plan))
    assert continuation is not None
    updated = {task["intent"]: task for task in continuation["tasks"]}
    housekeeping = updated["housekeeping_request"]
    maintenance = updated["maintenance_request"]
    assert housekeeping["slots"]["issue"] == (
        by_intent["housekeeping_request"]["slots"]["issue"])
    assert housekeeping["slots"]["room_number"] == "204"
    assert maintenance["slots"]["room_number"] == "204"
    assert maintenance["slots"].get("issue")
    assert housekeeping["status"] == "ready_for_backend"
    assert maintenance["status"] == "ready_for_backend"
    assert housekeeping["missing_slots"] == []
    assert maintenance["missing_slots"] == []

    reply = pipeline.planner.format_response(continuation, language="en")
    assert MI.INTRO_TEXT["en"] in reply
    assert MI.ACK_TEXT["en"] in reply
    assert "Please share:" not in reply


def test_continuation_accepts_bare_room_number():
    pipeline = make_pipeline()
    plan = pipeline.plan("Please clean my room and fix the AC")
    continuation = pipeline.continue_tasks(
        "204", conversation_state=make_state(plan))
    assert continuation is not None
    by_intent = {task["intent"]: task for task in continuation["tasks"]}
    assert by_intent["housekeeping_request"]["slots"]["room_number"] == "204"
    assert by_intent["housekeeping_request"]["slots"]["issue"] == (
        "Please clean my room")
    assert by_intent["maintenance_request"]["slots"]["room_number"] == "204"
    assert by_intent["maintenance_request"]["slots"]["issue"] == "fix the AC"
    assert by_intent["housekeeping_request"]["status"] == "ready_for_backend"
    assert by_intent["maintenance_request"]["status"] == "ready_for_backend"


def test_date_extraction_supports_month_names_ordinals_and_relative_days():
    slots = MI.extract_slots(
        "Check in on 20th December and check out on 22nd December")
    assert slots["check_in_date"] == "20th December"
    assert slots["check_out_date"] == "22nd December"

    slots = MI.extract_slots("Book from December 20th to December 22nd, 2026")
    assert slots["check_in_date"] == "December 20th"
    assert slots["check_out_date"] == "December 22nd, 2026"

    slots = MI.extract_slots(
        "Check in tomorrow and check out the day after tomorrow")
    assert slots["check_in_date"] == "tomorrow"
    assert slots["check_out_date"] == "day after tomorrow"


def test_booking_continuation_accepts_month_name_dates():
    pipeline = make_pipeline()
    plan = pipeline.plan("Book a room for two people")
    state = make_state(plan)
    first = pipeline.continue_tasks(
        "Check in on 20th December", conversation_state=state)
    assert first is not None
    booking = next(
        task for task in first["tasks"] if task["intent"] == "new_booking")
    assert booking["slots"]["check_in_date"] == "20th December"
    assert booking["missing_slots"] == ["check_out_date", "room_type"]

    second = pipeline.continue_tasks(
        "Check out on 22nd December", conversation_state=make_state(first))
    assert second is not None
    booking = next(
        task for task in second["tasks"] if task["intent"] == "new_booking")
    assert booking["slots"]["check_out_date"] == "22nd December"
    assert booking["missing_slots"] == ["room_type"]

    final = pipeline.continue_tasks(
        "Deluxe room", conversation_state=make_state(second))
    booking = next(
        task for task in final["tasks"] if task["intent"] == "new_booking")
    assert booking["status"] == "ready_for_backend"
    assert booking["slots"]["check_in_date"] == "20th December"
    assert booking["slots"]["check_out_date"] == "22nd December"
    assert booking["slots"]["room_type"] == "Deluxe"


def test_ollama_payload_parsing_handles_fenced_json():
    payload = MI._load_json_payload(
        '```json\n{"status":"ok","tasks":[{"local_id":"T1"}]}\n```')
    assert payload["status"] == "ok"
    assert payload["tasks"][0]["local_id"] == "T1"
    with pytest.raises(ValueError):
        MI._load_json_payload("not json")


def test_three_tasks_use_plural_intro():
    pipeline = make_pipeline()
    plan = pipeline.plan("Book a room, clean my room and fix the AC")
    assert plan["task_count"] == 3
    assert MI.INTRO_TEXT_MANY["en"] in plan["response_text"]
    assert "both requests" not in plan["response_text"]


def test_confirmation_reply_advances_ready_multi_intent_tasks():
    pipeline = make_pipeline()
    plan = pipeline.plan("Please clean my room and fix the AC")
    filled = pipeline.continue_tasks(
        "Room 204", conversation_state=make_state(plan))
    assert all(
        task["status"] == "ready_for_backend"
        for task in filled["tasks"])
    confirmed = pipeline.confirm_ready_tasks(
        "Yes, please proceed.", conversation_state=make_state(filled),
        language="en")
    assert confirmed is not None
    assert confirmed["source"] == "confirmation"
    assert confirmed["status"] == "completed"
    assert confirmed["response_text"] == MI.CONFIRM_ACK_TEXT["en"]
    assert all(
        task["status"] == "completed"
        and task["confirmation_received"] is True
        for task in confirmed["tasks"])
    assert MI.is_confirmation_reply("Yes, please proceed.") is True
    assert MI.is_confirmation_reply("haan please") is True
    assert MI.is_confirmation_reply("what is the wifi password") is False


def test_confirmation_is_not_applied_until_tasks_are_ready():
    pipeline = make_pipeline()
    plan = pipeline.plan("Please clean my room and fix the AC")
    assert pipeline.confirm_ready_tasks(
        "Yes, please proceed.", conversation_state=make_state(plan)) is None
