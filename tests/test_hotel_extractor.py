import os
import sys

WEBAPP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "webapp")
if WEBAPP not in sys.path:
    sys.path.append(WEBAPP)

from hotel_extractor import (  # noqa: E402
    booking_correction_detected,
    booking_signature,
    extract_hotel_slots,
)


PENDING_BOOKING = {
    "pending_intent": "new_booking",
    "pending_slots": [
        "check_in_date", "check_out_date", "guest_count", "room_type"],
    "slots": {},
}


def test_compound_booking_answer_and_room_question():
    result = extract_hotel_slots(
        "I would check in on 15th nov, leave on 17th nov and we are 2 "
        "guests and please describe what are different type of rooms "
        "are there?",
        previous_state=PENDING_BOOKING,
    )
    assert result["slots"] == {
        "guest_count": 2,
        "check_in_date": "15th nov",
        "check_out_date": "17th nov",
    }
    assert result["metadata"]["room_type_question"] is True
    assert result["metadata"]["room_type_unknown"] is False
    assert result["metadata"]["room_options_requested"] is True


def test_from_scratch_compound_extracts_all_booking_slots():
    result = extract_hotel_slots(
        "I would check in on 15th nov, leave on 17th nov and we are 2 "
        "guests and please describe what are different type of rooms "
        "are there?")
    assert result["slots"] == {
        "guest_count": 2,
        "check_in_date": "15th nov",
        "check_out_date": "17th nov",
    }
    assert result["metadata"]["room_options_requested"] is True


def test_reversed_labeled_dates_keep_semantic_roles():
    result = extract_hotel_slots(
        "check out on 17th nov and check in on 15th nov")
    assert result["slots"] == {
        "check_in_date": "15th nov",
        "check_out_date": "17th nov",
    }


def test_unknown_room_type_keeps_slot_pending_and_requests_options():
    state = {
        "pending_intent": "new_booking",
        "pending_slots": ["room_type"],
        "slots": {
            "check_in_date": "15th nov",
            "check_out_date": "17th nov",
            "guest_count": 2,
        },
    }
    for text in (
            "I don't know the room type", "I don't know",
            "no preference", "koi bhi", "mujhe room type nahi pata"):
        result = extract_hotel_slots(text, previous_state=state)
        assert result["slots"] == {}
        assert result["metadata"]["room_type_unknown"] is True
        assert result["metadata"]["room_options_requested"] is True


def test_room_type_name_and_ordinal_fill_pending_room_type():
    state = {
        "pending_intent": "new_booking",
        "pending_slots": ["room_type"],
        "slots": {
            "check_in_date": "15th nov",
            "check_out_date": "17th nov",
            "guest_count": 2,
        },
    }
    assert extract_hotel_slots(
        "Deluxe", previous_state=state)["slots"] == {"room_type": "Deluxe"}
    assert extract_hotel_slots(
        "I will take the second one", previous_state=state
    )["slots"] == {"room_type": "Deluxe"}
    assert extract_hotel_slots(
        "2 guests", previous_state=state)["slots"] == {"guest_count": 2}


def test_room_type_statement_is_not_room_options_question():
    result = extract_hotel_slots("room type is deluxe")
    assert result["slots"] == {"room_type": "Deluxe"}
    assert result["metadata"]["room_type_question"] is False
    assert result["metadata"]["room_options_requested"] is False


def test_pending_dates_and_guests_are_filled_from_one_turn():
    state = {
        "pending_intent": "new_booking",
        "pending_slots": ["check_in_date", "check_out_date", "guest_count"],
        "slots": {},
    }
    result = extract_hotel_slots(
        "15th nov to 17th nov and number gifts are 2",
        previous_state=state)
    assert result["slots"] == {
        "check_in_date": "15th nov",
        "check_out_date": "17th nov",
        "guest_count": 2,
    }


def test_checking_tomorrow_and_checkout_later_without_guest_count():
    result = extract_hotel_slots(
        "I would like to choose family one and my checking would be "
        "tomorrow at check out would be around 5 days later",
        previous_state=PENDING_BOOKING,
    )
    assert result["slots"] == {
        "room_type": "Family",
        "check_in_date": "tomorrow",
        "check_out_date": "5 days later",
    }


def test_confirmed_guest_count_correction_phrase():
    state = {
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
    }
    result = extract_hotel_slots(
        "sorry the guest number is only one", previous_state=state)
    assert result["slots"] == {"guest_count": 1}


def test_hindi_full_booking_and_guest_count_do_not_leak_room_type():
    result = extract_hotel_slots(
        "मुझे 26 दिसंबर से 28 दिसंबर तक 2 मेहमान के लिए डीलक्स कमरा "
        "बुक करना है")
    assert result["slots"] == {
        "room_type": "Deluxe",
        "guest_count": 2,
        "check_in_date": "26 दिसंबर",
        "check_out_date": "28 दिसंबर",
    }
    guest_only = extract_hotel_slots("2 मेहमान")
    assert guest_only["slots"] == {"guest_count": 2}
    correction = extract_hotel_slots("3 मेहमान कर दीजिए")
    assert correction["slots"] == {"guest_count": 3}


def test_typo_rooms_children_and_multiple_rooms():
    typo = extract_hotel_slots(
        "I want to book a delux room for 2 adults and 1 child from "
        "26 December to 28 December.")
    assert typo["slots"]["room_type"] == "Deluxe"
    assert typo["slots"]["guest_count"] == 3
    premium = extract_hotel_slots(
        "Book a premimum room for 2 guests from 26 December to 28 December")
    assert premium["slots"]["room_type"] == "Premium"
    multi = extract_hotel_slots(
        "I want to book 2 Deluxe rooms for 4 guests from 26 December to "
        "28 December.")
    assert multi["slots"]["room_count"] == 2
    word_count = extract_hotel_slots(
        "I need two rooms", previous_state={
            "pending_intent": "new_booking",
            "pending_slots": ["room_count"],
            "slots": {},
        })
    assert word_count["slots"]["room_count"] == 2


def test_correction_restating_same_value_is_not_a_duplicate_booking():
    confirmed = {
        "slots": {
            "check_in_date": "26 December",
            "check_out_date": "28 December",
            "guest_count": 2,
            "room_type": "Deluxe",
            "booking_status": "confirmed",
        }
    }
    same_value = extract_hotel_slots("No, I meant 2 guests, not 4.")
    assert booking_correction_detected(
        "No, I meant 2 guests, not 4.", confirmed, same_value["slots"], 0
    ) is True
    changed = extract_hotel_slots("Actually make it 4 guests.")
    assert booking_correction_detected(
        "Actually make it 4 guests.", confirmed, changed["slots"], 0
    ) is True
    assert booking_signature(confirmed["slots"]) == booking_signature(
        dict(confirmed["slots"], guest_count=2)
    )
    # A plain re-booking request is not a correction and still hits the
    # duplicate guard.
    repeat = extract_hotel_slots(
        "I want to book a Deluxe room for 2 guests "
        "from 26 December to 28 December"
    )
    assert booking_correction_detected(
        "I want to book a Deluxe room for 2 guests "
        "from 26 December to 28 December",
        confirmed,
        repeat["slots"],
        0,
    ) is False
    # Modification requests stay in the modification flow.
    modify = "Can I change my check-in to 27 December?"
    assert booking_correction_detected(
        modify, confirmed, extract_hotel_slots(modify)["slots"], 0
    ) is False


def test_reservation_reference_ignores_generic_status_and_details():
    for question in (
            "What is my reservation status?",
            "Can you check my reservation details?",
            "What is my reservation reference?"):
        assert "reservation_reference" not in extract_hotel_slots(
            question)["slots"]
    assert extract_hotel_slots(
        "my confirmation number is ABC123")["slots"][
            "reservation_reference"] == "ABC123"
    assert extract_hotel_slots(
        "reservation reference is ABC123")["slots"][
            "reservation_reference"] == "ABC123"
