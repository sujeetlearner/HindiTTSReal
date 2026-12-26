import os
import sys
from datetime import date

WEBAPP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "webapp")
if WEBAPP not in sys.path:
    sys.path.append(WEBAPP)

from hotel_normalization import (  # noqa: E402
    format_iso_display,
    normalize_room_type,
    normalize_slot_value,
    normalize_slots,
    parse_date_to_iso,
    resolve_relative_later_date,
    validate_date_pair,
)


REF = date(2026, 12, 23)


def test_parse_explicit_dates_and_rollover():
    assert parse_date_to_iso("2026-12-25", REF) == ("2026-12-25", None)
    assert parse_date_to_iso("25/12/2026", REF) == ("2026-12-25", None)
    assert parse_date_to_iso("25.12.2026", REF) == ("2026-12-25", None)
    assert parse_date_to_iso("15th November", REF) == ("2027-11-15", None)
    assert parse_date_to_iso("December 25th, 2026", REF) == (
        "2026-12-25", None)
    assert parse_date_to_iso("15 nov 2027", REF) == ("2027-11-15", None)


def test_parse_relative_dates_with_fixed_reference():
    assert parse_date_to_iso("today", REF) == ("2026-12-23", None)
    assert parse_date_to_iso("tomorrow", REF) == ("2026-12-24", None)
    assert parse_date_to_iso("day after tomorrow", REF) == (
        "2026-12-25", None)
    assert parse_date_to_iso("aaj", REF) == ("2026-12-23", None)
    assert parse_date_to_iso("kal", REF) == ("2026-12-24", None)
    assert parse_date_to_iso("parso", REF) == ("2026-12-25", None)
    assert parse_date_to_iso("next Friday", REF) == ("2026-12-25", None)
    assert parse_date_to_iso("this weekend", REF) == ("2026-12-26", None)
    assert parse_date_to_iso("next week", REF) == ("2026-12-30", None)
    assert parse_date_to_iso("next month", REF) == ("2027-01-23", None)
    assert parse_date_to_iso("fifteenth of next month", REF) == (
        "2027-01-15", None)
    assert parse_date_to_iso("15th of next month", REF) == (
        "2027-01-15", None)
    assert parse_date_to_iso("fifteenth of December", REF) == (
        "2027-12-15", None)
    assert parse_date_to_iso("December fifteenth", REF) == (
        "2027-12-15", None)


def test_parse_rejects_past_and_invalid_dates():
    assert parse_date_to_iso("2020-01-01", REF) == (None, "date_in_past")
    assert parse_date_to_iso("15 November 2026", REF) == (
        None, "date_in_past")
    assert parse_date_to_iso("15/13/2026", REF) == (None, "invalid_date")
    assert parse_date_to_iso("bad date", REF) == (None, "unparsed_date")
    assert parse_date_to_iso("", REF) == (None, "missing_date")


def test_provided_iso_is_used_when_raw_is_unparsed_or_missing():
    value, error = normalize_slot_value(
        "check_in_date", "fifteenth of next month", REF,
        provided_date_iso="2027-01-15")
    assert error is None
    assert value == "2027-01-15"
    value, error = normalize_slot_value(
        "check_in_date", None, REF, provided_date_iso="2027-01-15")
    assert error is None
    assert value == "2027-01-15"
    value, error = normalize_slot_value(
        "check_in_date", "15th nov", REF,
        provided_date_iso="2026-11-15")
    assert value == "2027-11-15"
    assert error is None


def test_room_type_normalization_and_validation():
    assert normalize_room_type("deluxe") == ("Deluxe", None)
    assert normalize_room_type("Delux") == ("Deluxe", None)
    assert normalize_room_type("delyx") == ("Deluxe", None)
    assert normalize_room_type("Standard room") == ("Standard", None)
    assert normalize_room_type("a suite") == ("Suite", None)
    assert normalize_room_type("Presidential") == (
        None, "invalid_room_type")
    assert normalize_room_type(None) == (None, "missing_room_type")


def test_integer_bounds_and_allowed_slots():
    normalized = normalize_slots({
        "guest_count": "2",
        "room_count": 1,
        "room_number": "room 512",
        "room_type": "Delux",
        "check_in_date": "15th nov",
        "check_out_date": "17th nov",
    }, reference_date=REF)
    assert normalized["errors"] == []
    assert normalized["normalized_slots"] == {
        "guest_count": 2,
        "room_count": 1,
        "room_number": "512",
        "room_type": "Deluxe",
        "check_in_date": "2027-11-15",
        "check_out_date": "2027-11-17",
    }
    assert normalize_slot_value("guest_count", 0, REF) == (
        None, "out_of_range")
    assert normalize_slot_value("guest_count", 51, REF) == (
        None, "out_of_range")
    assert normalize_slot_value("room_count", 21, REF) == (
        None, "out_of_range")
    result = normalize_slots({
        "unknown_slot": "x",
        "guest_count": 0,
        "room_type": "Castle",
    }, reference_date=REF)
    assert "unknown_slot" not in result["normalized_slots"]
    assert "guest_count" not in result["normalized_slots"]
    assert "room_type" not in result["normalized_slots"]
    assert {error["slot"] for error in result["errors"]} == {
        "guest_count", "room_type", "unknown_slot"}


def test_date_pair_validation():
    invalid_pair = normalize_slots({
        "check_in_date": "17th nov",
        "check_out_date": "15th nov",
    }, reference_date=REF)
    assert invalid_pair["normalized_slots"] == {}
    assert invalid_pair["errors"][0]["code"] == "check_out_not_after_check_in"
    same_day = normalize_slots({
        "check_in_date": "15th nov",
        "check_out_date": "15th nov",
    }, reference_date=REF)
    assert same_day["normalized_slots"] == {}
    assert same_day["errors"][0]["code"] == "check_out_not_after_check_in"
    pair = validate_date_pair({
        "check_in_date": "2027-11-15",
        "check_out_date": "2027-11-14",
    }, reference_date=REF)
    assert pair["errors"][0]["code"] == "check_out_not_after_check_in"
    assert set(pair["remove_slots"]) == {
        "check_in_date", "check_out_date"}


def test_format_iso_display():
    assert format_iso_display("2027-11-15") == "15 Nov 2027"
    assert format_iso_display("not-a-date") == "not-a-date"


def test_relative_later_checkout_uses_check_in_date():
    normalized = normalize_slots({
        "check_in_date": "tomorrow",
        "check_out_date": "5 days later",
    }, reference_date=REF)
    assert normalized["errors"] == []
    assert normalized["normalized_slots"] == {
        "check_in_date": "2026-12-24",
        "check_out_date": "2026-12-29",
    }
    reordered = normalize_slots({
        "check_out_date": "5 days later",
        "check_in_date": "tomorrow",
    }, reference_date=REF)
    assert reordered["normalized_slots"] == {
        "check_in_date": "2026-12-24",
        "check_out_date": "2026-12-29",
    }
    assert resolve_relative_later_date(
        "about 5 days later", "2026-12-26") == "2026-12-31"
    assert resolve_relative_later_date("one week later", "2026-12-26") == (
        "2027-01-02")
    assert resolve_relative_later_date("5 days later", None) is None


def test_stay_night_helpers_and_hindi_month_normalization():
    from hotel_normalization import (
        add_nights_to_iso,
        extract_stay_nights,
        format_day_month_iso,
    )
    assert extract_stay_nights("for 2 nights") == 2
    assert extract_stay_nights("Make it 3 nights.") == 3
    assert extract_stay_nights("for 1 night") == 1
    assert extract_stay_nights("for 2 days") is None
    assert add_nights_to_iso("2026-12-26", 2) == "2026-12-28"
    assert add_nights_to_iso(None, 2) is None
    assert format_day_month_iso("2026-12-29") == "29 December"
    normalized = normalize_slots({
        "check_in_date": "26 दिसंबर",
        "check_out_date": "28 दिसंबर",
        "room_type": "डीलक्स",
    }, reference_date=REF)
    assert normalized["errors"] == []
    assert normalized["normalized_slots"] == {
        "check_in_date": "2026-12-26",
        "check_out_date": "2026-12-28",
        "room_type": "Deluxe",
    }
