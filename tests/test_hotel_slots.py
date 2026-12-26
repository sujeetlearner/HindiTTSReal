import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEBAPP = os.path.join(ROOT, "webapp")
if WEBAPP not in sys.path:
    sys.path.append(WEBAPP)

from hotel_slots import (  # noqa: E402
    ROOM_TYPE_OPTIONS,
    asks_room_types,
    extract_guest_count,
    extract_room_ordinal_choice,
    extract_room_type,
    is_no_preference,
    number_value,
)


@pytest.mark.parametrize("text, expected", [
    ("number of guests are 2", 2),
    ("number guests are 2", 2),
    ("guests are 2", 2),
    ("guest count is 2", 2),
    ("guests: 2", 2),
    ("number gifts are 2", 2),
    ("2 guests", 2),
    ("2 people", 2),
    ("2 adults", 2),
    ("two guests", 2),
    ("we are 2", 2),
    ("party of 2", 2),
    ("for two", 2),
    ("book a room for 2", 2),
    ("number guests are two", 2),
    ("guest number is only one", 1),
    ("guests are only 2", 2),
    ("number of guests are just two", 2),
    ("do log", 2),
])
def test_extract_guest_count_natural_phrases(text, expected):
    assert extract_guest_count(text) == expected


@pytest.mark.parametrize("text", [
    "book a room for 2 nights",
    "two rooms",
    "15th November",
    "Deluxe room",
    "I don't know",
    "",
])
def test_extract_guest_count_ignores_non_guest_numbers(text):
    assert extract_guest_count(text) is None


@pytest.mark.parametrize("text", [
    "I don't know",
    "dont know",
    "no preference",
    "not sure",
    "I'm not sure",
    "any",
    "anything",
    "whatever",
    "koi bhi",
    "prefer room type is I don't know",
    "no preference for room type",
    "any room type is fine",
    "any is fine",
    "anything is okay",
    "पता नहीं",
    "mujhe room type nahi pata",
    "room type nahi pata",
    "pata nahi",
    "nahi maloom",
    "koi farak nahi",
    "jo bhi",
    "नहीं पता",
])
def test_no_preference_detection(text):
    assert is_no_preference(text) is True


@pytest.mark.parametrize("text", [
    "Deluxe room",
    "2 guests",
    "I want to book a room",
    "room number 204",
])
def test_no_preference_detection_negative(text):
    assert is_no_preference(text) is False


def test_number_value_supports_digits_and_hinglish_words():
    assert number_value("2") == 2
    assert number_value("two") == 2
    assert number_value("do") == 2
    assert number_value("chaar") == 4
    assert number_value("not-a-number") is None


@pytest.mark.parametrize("text, expected", [
    ("Deluxe room please", "Deluxe"),
    ("standard", "Standard"),
    ("I want the suite", "Suite"),
    ("family room", "Family"),
    ("room type is premium", "Premium"),
    ("no preference", None),
])
def test_extract_room_type(text, expected):
    assert extract_room_type(text) == expected


def test_room_type_options_constant():
    assert ROOM_TYPE_OPTIONS == (
        "Standard", "Deluxe", "Premium", "Suite", "Family")


@pytest.mark.parametrize("text, expected", [
    ("the second one", "Deluxe"),
    ("option 2", "Deluxe"),
    ("3", "Premium"),
    ("fifth choice", "Family"),
    ("I prefer the first one", "Standard"),
    ("second option for 2 guests", None),
    ("book for 2 people", None),
    ("", None),
])
def test_extract_room_ordinal_choice(text, expected):
    assert extract_room_ordinal_choice(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("What different types of rooms are there?", True),
    ("Please describe the room types", True),
    ("room types", True),
    ("What room types are available?", True),
    ("deluxe room", False),
    ("room type is deluxe", False),
    ("How much is the room price?", False),
    ("What is the room price?", False),
    ("What is the room number?", False),
    ("Tell me about rooms", True),
])
def test_asks_room_types(text, expected):
    assert asks_room_types(text) is expected


@pytest.mark.parametrize("text, expected", [
    ("Book a Deluxe room for 2 adults and 1 child", 3),
    ("Book a room for 2 adults and 2 children", 4),
    ("2 adults and 1 kid", 3),
    ("2 गेस्ट", None),
    ("2 मेहमान", 2),
])
def test_child_guest_counts_are_added(text, expected):
    assert extract_guest_count(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("I want a delyx room", "Deluxe"),
    ("I want a premimum room", "Premium"),
    ("मुझे डीलक्स कमरा चाहिए", "Deluxe"),
    ("फैमिली कमरा चाहिए", "Family"),
])
def test_room_typos_and_hindi_aliases(text, expected):
    assert extract_room_type(text) == expected


def test_hindi_guest_count_is_not_read_as_room_ordinal():
    assert extract_room_ordinal_choice("2 मेहमान") is None
    assert extract_room_ordinal_choice("3 मेहमान कर दीजिए") is None
    assert extract_room_ordinal_choice("3") == "Premium"


def test_specific_room_and_availability_are_not_room_type_questions():
    assert asks_room_types("Tell me about the Deluxe room.") is False
    assert asks_room_types("Are rooms available tonight?") is False
    assert asks_room_types("What different types of rooms are there?") is True
