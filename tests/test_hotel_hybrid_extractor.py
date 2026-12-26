import os
import sys
from datetime import date

WEBAPP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "webapp")
if WEBAPP not in sys.path:
    sys.path.append(WEBAPP)

from hotel_hybrid_extractor import (  # noqa: E402
    extract_hotel_slots_hybrid,
    reset_llm_runtime_state,
)


REF = date(2026, 12, 23)


class FakeLLM:
    def __init__(self, result):
        self.result = result
        self.calls = []
        self.model = "fake:model"

    def extract(self, text, previous_state=None, language="auto"):
        self.calls.append({
            "text": text,
            "previous_state": previous_state,
            "language": language,
        })
        return dict(self.result)


def test_compound_core_booking_skips_llm_and_normalizes_dates():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"room_type": "Suite"},
        "confidence": 0.99,
    })
    previous = {
        "pending_intent": "new_booking",
        "pending_slots": [
            "check_in_date", "check_out_date", "guest_count", "room_type"],
        "slots": {},
    }
    result = extract_hotel_slots_hybrid(
        "I would check in on 15th nov, leave on 17th nov and we are 2 "
        "guests and please describe what are different type of rooms are "
        "there?",
        previous_state=previous,
        llm_client=fake,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert fake.calls == []
    assert meta["llm_attempted"] is False
    assert meta["llm_skipped_reason"] == "deterministic_pending_resolved"
    assert result["slots"] == {
        "guest_count": 2,
        "check_in_date": "15th nov",
        "check_out_date": "17th nov",
    }
    assert meta["normalized_slots"] == {
        "guest_count": 2,
        "check_in_date": "2027-11-15",
        "check_out_date": "2027-11-17",
    }
    assert meta["extraction_sources"] == {
        "guest_count": "deterministic",
        "check_in_date": "deterministic",
        "check_out_date": "deterministic",
    }
    assert meta["room_options_requested"] is True


def test_auto_llm_extracts_implicit_guests_and_novel_date():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {
            "guest_count": 2,
            "check_in_date": "next Friday",
        },
        "normalized_dates": {"check_in_date": "2026-12-25"},
        "confidence": 0.92,
        "intent_hint": "new_booking",
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "my wife and I will arrive next Friday",
        llm_client=fake,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert len(fake.calls) == 1
    assert meta["llm_used"] is True
    assert meta["llm_applied"] is True
    assert meta["llm_intent_hint"] == "new_booking"
    assert meta["extraction_sources"] == {
        "check_in_date": "deterministic",
        "guest_count": "llm",
    }
    assert result["slots"] == {
        "check_in_date": "next Friday",
        "guest_count": 2,
    }
    assert meta["normalized_slots"] == {
        "check_in_date": "2026-12-25",
        "guest_count": 2,
    }


def test_llm_typo_room_type_is_canonicalized_and_guest_requires_evidence():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"room_type": "Delux room", "guest_count": "2"},
        "confidence": 0.9,
        "intent_hint": "new_booking",
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "I want a deluks room",
        llm_client=fake,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert len(fake.calls) == 1
    assert result["slots"] == {"room_type": "Deluxe"}
    assert meta["normalized_slots"] == {"room_type": "Deluxe"}
    assert meta["llm_added_slots"] == ["room_type"]
    assert meta["extraction_sources"] == {"room_type": "llm"}
    assert {"slot": "guest_count", "reason": "missing_evidence"} in (
        meta["llm_rejected_slots"])


def test_low_confidence_and_uncertain_fields_are_not_applied():
    low = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"guest_count": 3},
        "confidence": 0.2,
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "2 guests arrive tomorrow",
        llm_client=low,
        mode="always",
        reference_date=REF,
    )
    meta = result["metadata"]
    assert meta["llm_attempted"] is True
    assert meta["llm_used"] is False
    assert meta["llm_applied"] is False
    assert meta["llm_skipped_reason"] == "llm_low_confidence"
    assert meta["llm_error_type"] == "low_confidence"
    assert result["slots"]["guest_count"] == 2
    assert meta["normalized_slots"]["guest_count"] == 2

    uncertain = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"guest_count": 4, "room_type": "Suite"},
        "confidence": 0.9,
        "uncertain_fields": ["room_type"],
    })
    result = extract_hotel_slots_hybrid(
        "we are a couple",
        llm_client=uncertain,
        mode="always",
        reference_date=REF,
    )
    meta = result["metadata"]
    assert result["slots"]["guest_count"] == 4
    assert "room_type" not in result["slots"]
    assert meta["llm_rejected_slots"] == [
        {"slot": "room_type", "reason": "uncertain"}]


def test_deterministic_precedence_records_conflict():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"guest_count": 3},
        "confidence": 0.95,
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "2 guests arrive tomorrow",
        llm_client=fake,
        mode="always",
        reference_date=REF,
    )
    meta = result["metadata"]
    assert result["slots"]["guest_count"] == 2
    assert meta["llm_conflicts"] == [{
        "slot": "guest_count",
        "deterministic": 2,
        "llm": 3,
    }]
    assert meta["extraction_sources"]["guest_count"] == "deterministic"


def test_invalid_llm_values_are_rejected():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {
            "guest_count": 999,
            "room_type": "Castle",
            "check_in_date": "17th nov",
            "check_out_date": "15th nov",
        },
        "confidence": 0.95,
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "book 17th nov to 15th nov for many people in a castle",
        llm_client=fake,
        mode="always",
        reference_date=REF,
    )
    meta = result["metadata"]
    assert result["slots"] == {}
    assert meta["normalized_slots"] == {}
    codes = {error.get("code") for error in meta["validation_errors"]}
    assert "out_of_range" in codes
    assert "invalid_room_type" in codes
    assert any(error.get("source") == "llm" for error in meta["validation_errors"])


def test_cross_turn_date_pair_validation_removes_invalid_new_date():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"check_out_date": "14th nov"},
        "confidence": 0.95,
        "uncertain_fields": [],
    })
    previous = {
        "slots": {"check_in_date": "15th nov"},
        "normalized_slots": {"check_in_date": "2027-11-15"},
        "pending_intent": "new_booking",
        "pending_slots": ["check_out_date"],
    }
    result = extract_hotel_slots_hybrid(
        "leave on 14th nov",
        previous_state=previous,
        llm_client=fake,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert "check_out_date" not in result["slots"]
    assert "check_out_date" not in meta["normalized_slots"]
    assert any(
        error.get("code") == "check_out_not_after_check_in"
        and error.get("source") == "merge"
        for error in meta["validation_errors"]
    )
    assert "check_out_date" not in meta["pending_fills"]


def test_llm_failure_and_timeout_do_not_break_deterministic_extraction():
    timeout = FakeLLM({
        "ok": False,
        "error_type": "timeout",
        "error": "timed out",
        "model": "fake:model",
    })
    result = extract_hotel_slots_hybrid(
        "2 guests arrive tomorrow",
        llm_client=timeout,
        mode="always",
        reference_date=REF,
    )
    meta = result["metadata"]
    assert result["slots"] == {
        "guest_count": 2,
        "check_in_date": "tomorrow",
    }
    assert meta["llm_attempted"] is True
    assert meta["llm_used"] is False
    assert meta["llm_error_type"] == "timeout"
    assert meta["normalized_slots"]["check_in_date"] == "2026-12-24"


def test_raising_llm_client_falls_back():
    class RaisingLLM:
        model = "fake:model"

        def extract(self, text, previous_state=None, language="auto"):
            raise RuntimeError("connection refused")

    result = extract_hotel_slots_hybrid(
        "2 guests arrive tomorrow",
        llm_client=RaisingLLM(),
        mode="always",
        reference_date=REF,
    )
    meta = result["metadata"]
    assert result["slots"]["guest_count"] == 2
    assert meta["llm_error_type"] == "RuntimeError"
    assert "connection refused" in meta["llm_error"]


def test_mode_off_always_and_fallback():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"room_type": "Suite"},
        "confidence": 0.9,
        "uncertain_fields": [],
    })
    off = extract_hotel_slots_hybrid(
        "I want a delyx room", llm_client=fake, mode="off",
        reference_date=REF)
    assert fake.calls == []
    assert off["metadata"]["llm_skipped_reason"] == "mode_off"

    always = extract_hotel_slots_hybrid(
        "hello", llm_client=fake, mode="always", reference_date=REF)
    assert len(fake.calls) == 1
    assert always["metadata"]["llm_attempted"] is True

    calls_before = len(fake.calls)
    fallback_skip = extract_hotel_slots_hybrid(
        "2 guests arrive tomorrow", llm_client=fake, mode="fallback",
        reference_date=REF)
    assert len(fake.calls) == calls_before
    assert fallback_skip["metadata"]["llm_skipped_reason"] == (
        "deterministic_result_present")

    fallback_call = extract_hotel_slots_hybrid(
        "I want a deluks room", llm_client=fake, mode="fallback",
        reference_date=REF)
    assert len(fake.calls) == calls_before + 1
    assert fallback_call["slots"]["room_type"] == "Suite"


def test_pending_informational_followup_skips_llm(monkeypatch):
    monkeypatch.setenv("HOTEL_EXTRACTION_MODE", "auto")
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"guest_count": 2},
        "confidence": 0.9,
        "uncertain_fields": [],
    })
    previous = {
        "pending_intent": "new_booking",
        "pending_slots": [
            "check_in_date", "check_out_date", "guest_count", "room_type"],
        "slots": {},
    }
    result = extract_hotel_slots_hybrid(
        "How much is the room per night?",
        previous_state=previous,
        llm_client=fake,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert fake.calls == []
    assert meta["llm_skipped_reason"] == "informational_question"
    assert result["slots"] == {}


def test_llm_unknown_room_type_and_question_flags():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {},
        "confidence": 0.9,
        "room_type_unknown": True,
        "room_type_question": False,
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "I want a room, help me select",
        llm_client=fake,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert len(fake.calls) == 1
    assert meta["llm_used"] is True
    assert meta["room_type_unknown"] is True
    assert meta["room_options_requested"] is True
    assert meta["llm_applied"] is True


def test_invalid_intent_hint_is_ignored():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"guest_count": 2},
        "confidence": 0.9,
        "intent_hint": "delete_everything",
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "we are a couple", llm_client=fake, reference_date=REF)
    assert result["metadata"]["llm_intent_hint"] is None
    assert result["slots"]["guest_count"] == 2


def test_reset_runtime_state_clears_cooldown():
    reset_llm_runtime_state()
    assert True

def test_llm_room_flags_are_gated_by_utterance_cues():
    false_flags = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"guest_count": 2},
        "confidence": 0.9,
        "room_type_question": True,
        "room_type_unknown": True,
        "intent_hint": "new_booking",
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "my wife and I will arrive next Friday",
        llm_client=false_flags,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert meta["room_type_question"] is False
    assert meta["room_type_unknown"] is False
    assert meta["room_options_requested"] is False
    assert meta["llm_intent_hint"] == "new_booking"

    typo = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"room_type": "Deluxe"},
        "confidence": 0.9,
        "room_type_question": True,
        "room_type_unknown": True,
        "intent_hint": "room_information",
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "I want a deluks room",
        llm_client=typo,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert result["slots"] == {"room_type": "Deluxe"}
    assert meta["room_type_question"] is False
    assert meta["room_type_unknown"] is False
    assert meta["room_options_requested"] is False
    assert meta["llm_intent_hint"] == "new_booking"

    explicit_unknown = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {},
        "confidence": 0.9,
        "room_type_unknown": True,
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "I want a room, surprise me",
        llm_client=explicit_unknown,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert len(explicit_unknown.calls) == 1
    assert meta["room_type_unknown"] is True
    assert meta["room_options_requested"] is True


def test_ordinal_relative_month_is_normalized_without_llm():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {},
        "confidence": 0.9,
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "We'll reach on the fifteenth of next month",
        llm_client=fake,
        mode="fallback",
        reference_date=REF,
    )
    meta = result["metadata"]
    assert fake.calls == []
    assert result["slots"] == {
        "check_in_date": "the fifteenth of next month",
    }
    assert meta["normalized_slots"] == {
        "check_in_date": "2027-01-15",
    }
    assert meta["extraction_sources"] == {
        "check_in_date": "deterministic",
    }

def test_auto_skips_llm_for_deterministic_core_booking_from_scratch():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"room_type": "Suite"},
        "confidence": 0.99,
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "I would check in on 15th nov, leave on 17th nov and we are 2 "
        "guests and please describe what are different type of rooms are "
        "there?",
        llm_client=fake,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert fake.calls == []
    assert meta["llm_attempted"] is False
    assert meta["llm_skipped_reason"] == "deterministic_room_question"
    assert meta["room_options_requested"] is True
    assert meta["normalized_slots"] == {
        "guest_count": 2,
        "check_in_date": "2027-11-15",
        "check_out_date": "2027-11-17",
    }


def test_auto_skips_llm_when_deterministic_slots_are_sufficient():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"room_type": "Suite"},
        "confidence": 0.99,
        "uncertain_fields": [],
    })
    result = extract_hotel_slots_hybrid(
        "Book from 15th nov to 17th nov for 2 guests in a deluxe room",
        llm_client=fake,
        reference_date=REF,
    )
    meta = result["metadata"]
    assert fake.calls == []
    assert meta["llm_attempted"] is False
    assert meta["llm_skipped_reason"] == "deterministic_slots_sufficient"
    assert result["slots"]["room_type"] == "Deluxe"
    assert result["slots"]["guest_count"] == 2
    assert meta["normalized_slots"]["check_in_date"] == "2027-11-15"



def test_live_trace_family_dates_skip_llm_and_reject_hallucinated_guests():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"room_type": "Family", "guest_count": 2},
        "confidence": 1.0,
        "uncertain_fields": ["guest_count"],
    })
    previous = {
        "pending_intent": "new_booking",
        "pending_slots": [
            "check_in_date", "check_out_date", "guest_count", "room_type"],
        "slots": {},
    }
    result = extract_hotel_slots_hybrid(
        "I would like to choose family one and my checking would be "
        "tomorrow at check out would be around 5 days later",
        previous_state=previous,
        llm_client=fake,
        reference_date=date(2026, 12, 25),
    )
    meta = result["metadata"]
    assert fake.calls == []
    assert meta["llm_skipped_reason"] == "deterministic_pending_resolved"
    assert result["slots"] == {
        "room_type": "Family",
        "check_in_date": "tomorrow",
        "check_out_date": "5 days later",
    }
    assert meta["normalized_slots"] == {
        "room_type": "Family",
        "check_in_date": "2026-12-26",
        "check_out_date": "2026-12-31",
    }


def test_live_trace_confirmed_guest_correction_skips_llm():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"room_type": "Family"},
        "confidence": 1.0,
        "intent_hint": "cancel_booking",
        "uncertain_fields": ["guest_count"],
    })
    previous = {
        "pending_intent": None,
        "pending_slots": [],
        "slots": {
            "room_type": "Family",
            "check_in_date": "today",
            "check_out_date": "5 days later",
            "guest_count": 2,
            "room_number": "512",
            "booking_status": "confirmed",
        },
        "normalized_slots": {
            "room_type": "Family",
            "check_in_date": "2026-12-25",
            "check_out_date": "2026-12-30",
            "guest_count": 2,
        },
    }
    result = extract_hotel_slots_hybrid(
        "sorry the guest number is only one",
        previous_state=previous,
        llm_client=fake,
        reference_date=date(2026, 12, 25),
    )
    meta = result["metadata"]
    assert fake.calls == []
    assert meta["llm_skipped_reason"] == "deterministic_slots_sufficient"
    assert result["slots"] == {"guest_count": 1}
    assert meta["normalized_slots"] == {"guest_count": 1}
    assert meta["extraction_sources"] == {"guest_count": "deterministic"}


def test_generic_booking_and_cueless_pending_turns_skip_llm():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"guest_count": 2},
        "confidence": 0.9,
        "uncertain_fields": [],
    })
    generic = extract_hotel_slots_hybrid(
        "I want to book a room",
        llm_client=fake,
        reference_date=REF,
    )
    assert fake.calls == []
    assert generic["metadata"]["llm_skipped_reason"] == (
        "generic_booking_request")
    assert generic["slots"] == {}

    previous = {
        "pending_intent": "new_booking",
        "pending_slots": [
            "check_in_date", "check_out_date", "guest_count", "room_type"],
        "slots": {},
    }
    for text in ("I would like to choose", "checking date"):
        result = extract_hotel_slots_hybrid(
            text,
            previous_state=previous,
            llm_client=fake,
            reference_date=REF,
        )
        assert fake.calls == []
        assert result["metadata"]["llm_skipped_reason"] == (
            "no_booking_data_signal")
        assert result["slots"] == {}


def test_pending_guest_only_state_skips_llm_on_date_correction():
    fake = FakeLLM({
        "ok": True,
        "model": "fake:model",
        "slots": {"guest_count": 2},
        "confidence": 0.9,
        "uncertain_fields": [],
    })
    previous = {
        "pending_intent": "new_booking",
        "pending_slots": ["guest_count"],
        "slots": {
            "room_type": "Family",
            "check_in_date": "tomorrow",
            "check_out_date": "5 days later",
        },
        "normalized_slots": {
            "room_type": "Family",
            "check_in_date": "2026-12-24",
            "check_out_date": "2026-12-29",
        },
    }
    result = extract_hotel_slots_hybrid(
        "checking date today",
        previous_state=previous,
        llm_client=fake,
        reference_date=REF,
    )
    assert fake.calls == []
    assert result["slots"] == {"check_in_date": "today"}
    assert result["metadata"]["llm_skipped_reason"] == (
        "no_pending_slot_cue")
