import os
import sys

WEBAPP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "webapp")
if WEBAPP not in sys.path:
    sys.path.append(WEBAPP)

from hotel_booking_responses import (  # noqa: E402
    BOOKING_CONFIRM_CLOSING,
    BOOKING_CONFIRM_INTRO,
    BOOKING_PROGRESS_PREFIXES,
    BOOKING_UNKNOWN_ROOM_ACK,
    booking_confirmation_segments,
    booking_confirmation_text,
    booking_progress_segments,
    compose_booking_incomplete_response,
    compose_booking_incomplete_response_segments,
    format_booking_progress,
    room_options_response,
)


SLOTS = {
    "check_in_date": "15th nov",
    "check_out_date": "17th nov",
    "guest_count": 2,
}


def test_progress_summary_only_mentions_known_slots():
    progress = format_booking_progress(SLOTS)
    assert "15th nov" in progress
    assert "17th nov" in progress
    assert "2 guests" in progress
    assert "room" not in progress.lower()


def test_incomplete_response_does_not_repeat_known_slots_and_lists_rooms():
    text = compose_booking_incomplete_response(
        SLOTS, ["room_type"], language="en", base_text="Sure.")
    assert "check-in on 15th nov" in text
    assert "check-out on 17th nov" in text
    assert "2 guests" in text
    assert "Standard" in text
    assert "Deluxe" in text
    assert "Premium" in text
    assert "Suite" in text
    assert "Family" in text
    assert "Please share" not in text


def test_unknown_room_response_apologizes_then_offers_options():
    text = compose_booking_incomplete_response(
        SLOTS, ["room_type"], language="en", room_unknown=True)
    assert text.startswith("I have noted")
    assert "No problem." in text
    assert "Which room type would you like to choose?" in text


def test_incomplete_response_formats_hindi_and_hinglish():
    hi = compose_booking_incomplete_response(
        SLOTS, ["room_type"], language="hi", room_unknown=True)
    hinglish = compose_booking_incomplete_response(
        SLOTS, ["room_type"], language="hinglish", room_unknown=True)
    assert "कोई बात नहीं" in hi
    assert "मैंने" in hi
    assert "Koi baat nahi" in hinglish
    assert "Maine" in hinglish


def test_booking_confirmation_includes_details_room_512_and_goodbye():
    slots = dict(SLOTS, room_type="Deluxe")
    text = booking_confirmation_text(
        slots, language="en", hotel_name="Demo Grand")
    assert "booking is confirmed" in text
    assert "15th nov" in text
    assert "17th nov" in text
    assert "2" in text
    assert "Deluxe" in text
    assert "512" in text
    assert "Demo Grand" in text
    assert "Goodbye" in text


def test_room_options_response_has_five_choices():
    text = room_options_response("en")
    for choice in ("Standard", "Deluxe", "Premium", "Suite", "Family"):
        assert choice in text


def test_progress_segments_preserve_text_and_isolate_dynamic_values():
    segments = booking_progress_segments(SLOTS)
    assert segments == [
        BOOKING_PROGRESS_PREFIXES["en"],
        "check-in on 15th nov, check-out on 17th nov and 2 guests.",
    ]
    assert " ".join(segments) == format_booking_progress(SLOTS)


def test_incomplete_segments_keep_static_prompts_and_room_options():
    segments = compose_booking_incomplete_response_segments(
        SLOTS, ["room_type"], language="en", base_text="Sure.")
    assert segments[0] == BOOKING_PROGRESS_PREFIXES["en"]
    assert segments[-1] == room_options_response("en")
    assert " ".join(segments) == compose_booking_incomplete_response(
        SLOTS, ["room_type"], language="en", base_text="Sure.")

    unknown = compose_booking_incomplete_response_segments(
        SLOTS, ["room_type"], language="hinglish", room_unknown=True)
    assert BOOKING_UNKNOWN_ROOM_ACK["hinglish"] in unknown
    assert " ".join(unknown) == compose_booking_incomplete_response(
        SLOTS, ["room_type"], language="hinglish", room_unknown=True)


def test_confirmation_segments_isolate_dynamic_details():
    slots = dict(SLOTS, room_type="Deluxe")
    segments = booking_confirmation_segments(
        slots, language="en", hotel_name="Demo Grand")
    assert segments == [
        BOOKING_CONFIRM_INTRO["en"],
        "Check-in: 15th nov; check-out: 17th nov; guests: 2; "
        "room type: Deluxe; room number: 512.",
        BOOKING_CONFIRM_CLOSING["en"].format(hotel_name="Demo Grand"),
    ]
    assert " ".join(segments) == booking_confirmation_text(
        slots, language="en", hotel_name="Demo Grand")


def test_duplicate_booking_response_is_language_specific():
    from hotel_booking_responses import duplicate_booking_response
    english = duplicate_booking_response("en")
    assert "already" in english.lower() or "existing" in english.lower()
    assert "confirmed" not in english.lower()
    assert duplicate_booking_response("hi") != english
    assert duplicate_booking_response("hinglish") != english


def test_room_count_is_shown_in_progress_and_confirmation():
    slots = dict(SLOTS, room_type="Deluxe", room_count=2)
    progress = format_booking_progress(slots)
    assert "2 rooms" in progress
    confirmation = booking_confirmation_text(
        slots, language="en", hotel_name="Demo Grand")
    assert "rooms: 2" in confirmation
    single = booking_confirmation_text(
        dict(SLOTS, room_type="Deluxe"), language="en",
        hotel_name="Demo Grand")
    assert "rooms:" not in single
