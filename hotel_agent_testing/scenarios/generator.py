"""Builds the deterministic, reviewable QA scenario suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def t(message: str, lang: Optional[str] = None, **expected: Any) -> Dict[str, Any]:
    item: Dict[str, Any] = {"message": message, "expected": expected}
    if lang:
        item["language"] = lang
    return item


def sc(
    scenario_id: str,
    category: str,
    name: str,
    persona: str,
    description: str,
    turns: List[Dict[str, Any]],
    *,
    initial_language: str = "en",
    checks: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    speaker: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "id": scenario_id,
        "name": name,
        "category": category,
        "persona": persona,
        "description": description,
        "initial_language": initial_language,
        "speaker": speaker,
        "turns": turns,
        "checks": checks or [],
        "tags": tags or [],
    }


def pending_booking_expected(
    missing: List[str], *, slots_extra: Optional[Dict[str, Any]] = None,
    pending_intent: str = "new_booking",
    reply_contains: Optional[List[str]] = None,
) -> Dict[str, Any]:
    expected: Dict[str, Any] = {
        "intent": "new_booking",
        "missing_slots": missing,
        "pending_intent": pending_intent,
        "pending_slots": missing,
    }
    if slots_extra:
        expected["slots"] = dict(slots_extra)
    if reply_contains:
        expected["reply_contains"] = reply_contains
    return expected


def confirm_turn(
    message: str,
    check_in: str,
    check_out: str,
    guests: int,
    room_type: str,
    *,
    language: Optional[str] = None,
    reply_contains: Optional[List[str]] = None,
    reply_not_contains: Optional[List[str]] = None,
    slots_extra: Optional[Dict[str, Any]] = None,
    normalized_extra: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    slots = {
        "booking_status": "confirmed",
        "guest_count": guests,
        "room_type": room_type,
        "room_number": "512",
    }
    if slots_extra:
        slots.update(slots_extra)
    normalized = {
        "check_in_date": check_in,
        "check_out_date": check_out,
        "guest_count": guests,
        "room_type": room_type,
    }
    if normalized_extra:
        normalized.update(normalized_extra)
    contents = reply_contains if reply_contains is not None else [
        "your booking is confirmed",
        "room number: 512",
    ]
    expected: Dict[str, Any] = {
        "intent": "new_booking",
        "sub_intent": "room_booking",
        "missing_slots": [],
        "pending_intent": None,
        "pending_slots": [],
        "slots": slots,
        "normalized": normalized,
        "reply_contains": contents,
    }
    if reply_not_contains:
        expected["reply_not_contains"] = reply_not_contains
    if language:
        expected["language"] = language
    if extra:
        expected.update(extra)
    return t(message, **expected)


def _basic_booking() -> List[Dict[str, Any]]:
    return [
        sc(
            "B01", "basic_booking", "Complete English booking with trailing period",
            "Aarav, leisure traveler",
            "One-shot Deluxe booking ending in a full stop; checks punctuation hygiene.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                    reply_contains=[
                        "your booking is confirmed", "check-in: 26 december",
                        "check-out: 28 december", "guests: 2",
                        "room type: deluxe", "room number: 512",
                    ],
                    reply_not_contains=["december.;", "december..", "december.,"],
                )
            ],
            tags=["happy_path", "punctuation"],
        ),
        sc(
            "B02", "basic_booking", "Implicit booking without word 'book'",
            "Meera, family traveler",
            "Standard room booking phrased as a preference rather than an explicit command.",
            [
                confirm_turn(
                    "I want a standard room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Standard",
                    reply_contains=["your booking is confirmed", "room type: standard"],
                )
            ],
            tags=["happy_path", "intent_detection"],
        ),
        sc(
            "B03", "basic_booking", "Suite booking with sentence period",
            "Rohan, business traveler",
            "Suite for three guests; checks Suite slot and punctuation.",
            [
                confirm_turn(
                    "Book a suite for 3 guests from 27 December to 30 December.",
                    "2026-12-27", "2026-12-30", 3, "Suite",
                    reply_not_contains=["december.;"],
                )
            ],
            tags=["happy_path", "punctuation"],
        ),
        sc(
            "B04", "basic_booking", "Premium booking with explicit 2027 year",
            "Kabir, couple",
            "Explicit future-year dates should stay in 2027.",
            [
                confirm_turn(
                    "Book a Premium room for 2 guests from 1 January 2027 to 4 January 2027.",
                    "2027-01-01", "2027-01-04", 2, "Premium",
                )
            ],
            tags=["happy_path", "dates"],
        ),
        sc(
            "B05", "basic_booking", "Family room for five",
            "Iyer family",
            "Family room with five guests; checks room type and count.",
            [
                confirm_turn(
                    "I want to book a Family room for 5 guests from 26 December to 29 December.",
                    "2026-12-26", "2026-12-29", 5, "Family",
                )
            ],
            tags=["happy_path", "family"],
        ),
        sc(
            "B06", "basic_booking", "Lowercase booking input",
            "sneha, quick texter",
            "All-lowercase request should normalize room type casing.",
            [
                confirm_turn(
                    "book a deluxe room for 2 guests from 26 december to 28 december",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                )
            ],
            tags=["happy_path", "normalization"],
        ),
        sc(
            "B07", "basic_booking", "Mixed-case room type",
            "Dev, casual caller",
            "Mixed-case STANDARD should normalize to Standard.",
            [
                confirm_turn(
                    "I want to book a StANDARD room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Standard",
                )
            ],
            tags=["happy_path", "normalization"],
        ),
        sc(
            "B08", "basic_booking", "Labeled check-in and check-out with word number",
            "Ananya, precise planner",
            "Uses 'check in on' and 'check out on' labels and 'two guests'.",
            [
                confirm_turn(
                    "Please reserve a room for two guests, standard, check in on 26 December and check out on 28 December.",
                    "2026-12-26", "2026-12-28", 2, "Standard",
                    reply_contains=[
                        "your booking is confirmed", "check-in: 26 december",
                        "check-out: 28 december", "guests: 2",
                    ],
                    reply_not_contains=["december.;"],
                )
            ],
            tags=["happy_path", "slot_roles"],
        ),
        sc(
            "B09", "basic_booking", "Reservation wording for Premium",
            "Vikram, frequent guest",
            "Uses 'make a reservation' phrasing.",
            [
                confirm_turn(
                    "Make a reservation for a premium room for 2 guests from 27 December to 29 December.",
                    "2026-12-27", "2026-12-29", 2, "Premium",
                    reply_not_contains=["december.;"],
                )
            ],
            tags=["happy_path"],
        ),
        sc(
            "B10", "basic_booking", "Explicit 2026 year dates",
            "Priya, local guest",
            "Explicit 2026 year in both dates should be preserved.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December 2026 to 28 December 2026.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                )
            ],
            tags=["happy_path", "dates"],
        ),
        sc(
            "B11", "basic_booking", "Day/month numeric dates",
            "Arjun, terse caller",
            "DD/MM numeric dates should resolve to December 2026.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26/12 to 28/12.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                )
            ],
            tags=["happy_path", "date_formats"],
        ),
        sc(
            "B12", "basic_booking", "ISO date range",
            "Nisha, app-style input",
            "ISO YYYY-MM-DD dates should be accepted.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 2026-12-26 to 2026-12-28.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                )
            ],
            tags=["happy_path", "date_formats"],
        ),
        sc(
            "B13", "basic_booking", "Ordinal date wording",
            "Farhan, formal speaker",
            "Uses '26th of December' and '28th of December'.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26th of December to 28th of December.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                    reply_not_contains=["december.;"],
                )
            ],
            tags=["happy_path", "date_formats"],
        ),
        sc(
            "B14", "basic_booking", "Month-first date range",
            "Tara, US-style speaker",
            "Uses 'December 26 to December 28'.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from December 26 to December 28.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                )
            ],
            tags=["happy_path", "date_formats"],
        ),
        sc(
            "B15", "basic_booking", "Compact day range",
            "Imran, fast speaker",
            "Uses '26 to 28 December'.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 to 28 December.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                )
            ],
            tags=["happy_path", "date_formats"],
        ),
        sc(
            "B16", "basic_booking", "Compact month-first range",
            "Sara, concise speaker",
            "Uses 'December 26 to 28'.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from December 26 to 28.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                )
            ],
            tags=["happy_path", "date_formats"],
        ),
        sc(
            "B17", "basic_booking", "Relative tomorrow check-in",
            "Neha, spontaneous traveler",
            "Tomorrow resolves relative to today in IST.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from tomorrow to 28 December.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                    reply_not_contains=["december.;"],
                )
            ],
            tags=["happy_path", "relative_dates"],
        ),
        sc(
            "B18", "basic_booking", "Same-day check-in",
            "Sameer, walk-in guest",
            "Today resolves to 2026-12-25.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from today to 28 December.",
                    "2026-12-25", "2026-12-28", 2, "Deluxe",
                    reply_not_contains=["december.;"],
                )
            ],
            tags=["happy_path", "relative_dates"],
        ),
        sc(
            "B19", "basic_booking", "Year-boundary stay",
            "Kavya, New Year guest",
            "30 December to 2 January must roll check-out into 2027.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 30 December to 2 January.",
                    "2026-12-30", "2027-01-02", 2, "Deluxe",
                )
            ],
            tags=["happy_path", "dates", "year_rollover"],
        ),
        sc(
            "B20", "basic_booking", "Word-number guests in full sentence",
            "Rahul, natural speaker",
            "Uses 'two guests' in a complete booking.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for two guests from 26 December to 28 December.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                    reply_contains=[
                        "your booking is confirmed", "guests: 2",
                        "room type: deluxe", "room number: 512",
                    ],
                    reply_not_contains=["december.;"],
                )
            ],
            tags=["happy_path", "word_number"],
        ),
        sc(
            "B21", "basic_booking", "Terse all-details answer after start",
            "Pooja, busy caller",
            "Starts booking then gives all slots in one terse chained answer.",
            [
                t(
                    "I want to book a room",
                    **pending_booking_expected(
                        ["check_in_date", "check_out_date", "guest_count", "room_type"],
                        reply_contains=["please share"],
                    ),
                ),
                confirm_turn(
                    "2 guests, Deluxe, 26-28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                ),
            ],
            tags=["happy_path", "multi_slot"],
        ),
        sc(
            "B22", "basic_booking", "Polite Family booking",
            "Gill family",
            "Polite family booking with 4 guests.",
            [
                confirm_turn(
                    "Book me a family room for 4 guests from 28 December to 31 December",
                    "2026-12-28", "2026-12-31", 4, "Family",
                )
            ],
            tags=["happy_path", "family"],
        ),
    ]


def _missing_information() -> List[Dict[str, Any]]:
    return [
        sc(
            "M01", "missing_information", "Open booking request asks all required slots",
            "Rina, first-time caller",
            "A generic booking request must ask for dates, guests, and room type.",
            [
                t(
                    "I want to book a room.",
                    **pending_booking_expected(
                        ["check_in_date", "check_out_date", "guest_count", "room_type"],
                        reply_contains=[
                            "please share: check-in date, check-out date, number of guests",
                            "which room type",
                        ],
                    )
                )
            ],
            tags=["slot_filling"],
        ),
        sc(
            "M02", "missing_information", "Slot-by-slot booking flow",
            "Anand, patient caller",
            "Provides one slot per turn in guest/dates/type order.",
            [
                t("I want to book a room.", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2}, reply_contains=["2 guests"])),
                t("26 December", **pending_booking_expected(
                    ["check_out_date", "room_type"],
                    slots_extra={"guest_count": 2, "check_in_date": "26 December"},
                    reply_contains=["check-in on 26 december"])),
                t("28 December", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "guest_count": 2, "check_in_date": "26 December",
                        "check_out_date": "28 December",
                    },
                    reply_contains=["check-out on 28 december"])),
                confirm_turn("Deluxe room", "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["slot_filling"],
        ),
        sc(
            "M03", "missing_information", "Dates-first booking flow",
            "Maya, decisive caller",
            "Dates then guests then room type.",
            [
                t("Book a room from 26 December to 28 December",
                  **pending_booking_expected(
                      ["guest_count", "room_type"],
                      slots_extra={
                          "check_in_date": "26 December",
                          "check_out_date": "28 December",
                      })),
                t("3 guests", **pending_booking_expected(
                    ["room_type"], slots_extra={"guest_count": 3},
                    reply_contains=["3 guests"])),
                confirm_turn("Suite", "2026-12-26", "2026-12-28", 3, "Suite"),
            ],
            tags=["slot_filling"],
        ),
        sc(
            "M04", "missing_information", "Room type only request",
            "Aditya, browsing caller",
            "Mentions only Deluxe and should ask for dates and guests.",
            [
                t("I want to book a Deluxe room.",
                  **pending_booking_expected(
                      ["check_in_date", "check_out_date", "guest_count"],
                      slots_extra={"room_type": "Deluxe"},
                      reply_contains=["a deluxe room", "please share"])),
            ],
            tags=["slot_filling"],
        ),
        sc(
            "M05", "missing_information", "Room type and guests only",
            "Zoya, couple",
            "Asks only for missing dates.",
            [
                t("I want to book a Deluxe room for 2 guests.",
                  **pending_booking_expected(
                      ["check_in_date", "check_out_date"],
                      slots_extra={"room_type": "Deluxe", "guest_count": 2},
                      reply_contains=["check-in date, check-out date"])),
            ],
            tags=["slot_filling"],
        ),
        sc(
            "M06", "missing_information", "Dates and room type without guests",
            "Nitin, quick planner",
            "Should ask only for number of guests.",
            [
                t("Book a Deluxe room from 26 December to 28 December.",
                  **pending_booking_expected(
                      ["guest_count"],
                      slots_extra={
                          "room_type": "Deluxe",
                          "check_in_date": "26 December",
                          "check_out_date": "28 December",
                      },
                      reply_contains=["number of guests"])),
            ],
            tags=["slot_filling"],
        ),
        sc(
            "M07", "missing_information", "Dates and guests without room type",
            "Lata, indecisive caller",
            "Should ask room type and list options.",
            [
                t("I want to book a room for 2 guests from 26 to 28 December.",
                  **pending_booking_expected(
                      ["room_type"],
                      slots_extra={"guest_count": 2},
                      reply_contains=["which room type", "standard"]))
            ],
            tags=["slot_filling"],
        ),
        sc(
            "M08", "missing_information", "Check-out missing with single date",
            "Jatin, overnight traveler",
            "Single date is check-in and check-out remains missing.",
            [
                t("I want to book a Deluxe room for 2 guests from 26 December.",
                  **pending_booking_expected(
                      ["check_out_date"],
                      slots_extra={"guest_count": 2, "room_type": "Deluxe"},
                      reply_contains=["check-out date"]))
            ],
            tags=["slot_filling", "dates"],
        ),
        sc(
            "M09", "missing_information", "Check-out supplied before check-in",
            "Sonal, partial planner",
            "Explicit checkout date should fill check_out and ask for check-in.",
            [
                t("Book a room for 2 guests, check out 28 December",
                  **pending_booking_expected(
                      ["check_in_date", "room_type"],
                      slots_extra={"guest_count": 2, "check_out_date": "28 December"},
                      reply_contains=["check-in date"]))
            ],
            tags=["slot_filling", "slot_roles"],
        ),
        sc(
            "M10", "missing_information", "Five-turn slot fill ending with Standard",
            "Kiran, phone caller",
            "Provides each slot separately and chooses Standard.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2})),
                t("26 December", **pending_booking_expected(
                    ["check_out_date", "room_type"],
                    slots_extra={"check_in_date": "26 December", "guest_count": 2})),
                t("28 December", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "check_in_date": "26 December", "check_out_date": "28 December",
                        "guest_count": 2,
                    })),
                confirm_turn("Standard", "2026-12-26", "2026-12-28", 2, "Standard"),
            ],
            tags=["slot_filling"],
        ),
        sc(
            "M11", "missing_information", "Ordinal room selection",
            "Bhavna, phone caller",
            "Chooses 'the first one' from offered room list -> Standard.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2})),
                t("26 December", **pending_booking_expected(
                    ["check_out_date", "room_type"],
                    slots_extra={"check_in_date": "26 December", "guest_count": 2})),
                t("28 December", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "check_in_date": "26 December", "check_out_date": "28 December",
                        "guest_count": 2,
                    })),
                confirm_turn("the first one", "2026-12-26", "2026-12-28", 2, "Standard"),
            ],
            tags=["slot_filling", "ordinal_room"],
        ),
        sc(
            "M12", "missing_information", "Out-of-order room before dates",
            "Vivek, eager caller",
            "Selects room type before dates; dates complete later.",
            [
                t("I want to book a room for 2 guests",
                  **pending_booking_expected(
                      ["check_in_date", "check_out_date", "room_type"],
                      slots_extra={"guest_count": 2})),
                t("Deluxe", **pending_booking_expected(
                    ["check_in_date", "check_out_date"],
                    slots_extra={"guest_count": 2, "room_type": "Deluxe"},
                    reply_contains=["a deluxe room"])),
                t("26 December", **pending_booking_expected(
                    ["check_out_date"],
                    slots_extra={
                        "guest_count": 2, "room_type": "Deluxe",
                        "check_in_date": "26 December",
                    })),
                confirm_turn("28 December", "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["slot_filling", "out_of_order"],
        ),
        sc(
            "M13", "missing_information", "Labeled compound date answer",
            "Ritika, organized caller",
            "Answers date labels together, then guest count, then room type.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("Check-in is 26 December and check-out is 28 December",
                  **pending_booking_expected(
                      ["guest_count", "room_type"],
                      slots_extra={
                          "check_in_date": "26 December",
                          "check_out_date": "28 December",
                      })),
                t("2 guests", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "check_in_date": "26 December",
                        "check_out_date": "28 December",
                        "guest_count": 2,
                    })),
                confirm_turn("Suite", "2026-12-26", "2026-12-28", 2, "Suite"),
            ],
            tags=["slot_filling", "multi_slot"],
        ),
        sc(
            "M14", "missing_information", "No room preference should not invent a room",
            "Deepak, flexible caller",
            "Says any room is fine; bot should not confirm an invented preference.",
            [
                t("Book a room for two guests from 26 December to 28 December, any room is fine",
                  intent="new_booking",
                  missing_slots=["room_type"],
                  pending_intent="new_booking",
                  pending_slots=["room_type"],
                  slots={"guest_count": 2},
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                      "guest_count": 2,
                  },
                  must_not_confirm_booking=True,
                  reply_contains=["room type"])
            ],
            tags=["slot_filling", "no_preference"],
        ),
    ]


def _corrections() -> List[Dict[str, Any]]:
    return [
        sc(
            "C01", "corrections", "Change guest count while room type pending",
            "Manish, changed plans",
            "Corrects party size from 2 to 4 while room type is missing.",
            [
                t("I want to book a room for 2 guests from 26 December to 28 December",
                  **pending_booking_expected(
                      ["room_type"],
                      slots_extra={"guest_count": 2})),
                t("Actually make it 4 guests.", **pending_booking_expected(
                    ["room_type"], slots_extra={"guest_count": 4},
                    reply_contains=["4 guests"])),
            ],
            tags=["correction"],
        ),
        sc(
            "C02", "corrections", "Upgrade room type after confirmation",
            "Shalini, upgrade seeker",
            "Changes a confirmed Standard booking to Deluxe.",
            [
                confirm_turn(
                    "I want a standard room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Standard"),
                t(
                    "Actually make it Deluxe.",
                    intent="new_booking",
                    slots={"booking_status": "confirmed", "room_type": "Deluxe", "guest_count": 2},
                    normalized={"room_type": "Deluxe", "guest_count": 2},
                    pending_intent=None,
                    reply_contains=["confirmed", "room type: deluxe"],
                ),
            ],
            tags=["correction"],
        ),
        sc(
            "C03", "corrections", "Correct both dates while pending",
            "Sunil, date change",
            "Replaces both check-in and check-out before room type is given.",
            [
                t("I want to book a room for 3 guests from 26 December to 28 December",
                  **pending_booking_expected(
                      ["room_type"], slots_extra={"guest_count": 3})),
                t("Wait, make check-in 27 December and check-out 30 December",
                  intent="new_booking",
                  missing_slots=["room_type"],
                  pending_intent="new_booking",
                  pending_slots=["room_type"],
                  slots={"guest_count": 3},
                  normalized={
                      "check_in_date": "2026-12-27",
                      "check_out_date": "2026-12-30",
                      "guest_count": 3,
                  },
                  reply_contains=["27 december", "30 december"]),
            ],
            tags=["correction"],
        ),
        sc(
            "C04", "corrections", "Change guest count after confirmation",
            "Vinod, flexible group",
            "Corrects confirmed party size from 2 to 4.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                confirm_turn(
                    "Actually make it 4 guests.", "2026-12-26", "2026-12-28", 4, "Deluxe",
                    reply_contains=["confirmed", "guests: 4"]),
            ],
            tags=["correction", "post_confirmation"],
        ),
        sc(
            "C05", "corrections", "Thank-you plus correction in one turn",
            "Hema, polite caller",
            "Says thanks and changes guests in one utterance; the change must be acknowledged.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t(
                    "Wait, thank you. Actually make it 4 guests.",
                    slots={"booking_status": "confirmed", "guest_count": 4},
                    normalized={"guest_count": 4},
                    reply_contains=["4"],
                ),
            ],
            tags=["correction", "mixed_intent"],
        ),
        sc(
            "C06", "corrections", "Backtrack guests twice",
            "Prakash, uncertain caller",
            "Changes 2 -> 4 -> 2 and final state must reflect 2.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                confirm_turn(
                    "No wait, actually make it 4 guests.",
                    "2026-12-26", "2026-12-28", 4, "Deluxe",
                    reply_contains=["confirmed", "guests: 4"]),
                confirm_turn(
                    "No, make it 2 guests.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                    reply_contains=["confirmed", "guests: 2"]),
            ],
            tags=["correction", "backtrack"],
        ),
        sc(
            "C07", "corrections", "Room type correction fills final pending slot",
            "Geeta, decisive caller",
            "Corrects room choice to Suite while it is the last missing slot.",
            [
                t("I want to book a room for 2 guests from 26 December to 28 December",
                  **pending_booking_expected(
                      ["room_type"], slots_extra={"guest_count": 2})),
                confirm_turn("Actually make it a suite.", "2026-12-26", "2026-12-28", 2, "Suite"),
            ],
            tags=["correction"],
        ),
        sc(
            "C08", "corrections", "Negated number correction",
            "Ramesh, clarifying speaker",
            "Says three guests, not two; must capture 3.",
            [
                t("I want to book a room for 2 guests from 26 December to 28 December",
                  **pending_booking_expected(
                      ["room_type"], slots_extra={"guest_count": 2})),
                t("Actually three guests, not two.",
                  **pending_booking_expected(
                      ["room_type"], slots_extra={"guest_count": 3},
                      reply_contains=["3 guests"])),
            ],
            tags=["correction", "negation"],
        ),
        sc(
            "C09", "corrections", "Change only check-in and keep check-out",
            "Ayesha, partial change",
            "Changes check-in to 27 December while keeping 28 December checkout.",
            [
                t("I want to book a room for 2 guests from 26 December to 28 December",
                  **pending_booking_expected(
                      ["room_type"], slots_extra={"guest_count": 2})),
                t("Change check-in to 27 December and keep the same check-out.",
                  pending_intent="new_booking",
                  pending_slots=["room_type"],
                  slots={
                      "guest_count": 2,
                      "check_in_date": "27 December",
                      "check_out_date": "28 December",
                  },
                  normalized={
                      "check_in_date": "2026-12-27",
                      "check_out_date": "2026-12-28",
                  },
                  reply_contains=["27 december"]),
            ],
            tags=["correction", "dates"],
        ),
        sc(
            "C10", "corrections", "Multi-field correction after confirmation",
            "Ritesh, upgraded plans",
            "Changes guests and room type together after confirmation.",
            [
                confirm_turn(
                    "Book a standard room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Standard"),
                confirm_turn(
                    "Change it to 3 guests and a Deluxe room.",
                    "2026-12-26", "2026-12-28", 3, "Deluxe",
                    reply_contains=["confirmed", "3", "deluxe"]),
            ],
            tags=["correction", "multi_slot"],
        ),
        sc(
            "C11", "corrections", "Correction after room list prompt",
            "Karan, last-second change",
            "Chooses Suite after all other slots are collected.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2})),
                t("26 December", **pending_booking_expected(
                    ["check_out_date", "room_type"],
                    slots_extra={"check_in_date": "26 December", "guest_count": 2})),
                t("28 December", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "check_in_date": "26 December", "check_out_date": "28 December",
                        "guest_count": 2,
                    })),
                confirm_turn("Actually make it a Suite", "2026-12-26", "2026-12-28", 2, "Suite"),
            ],
            tags=["correction"],
        ),
        sc(
            "C12", "corrections", "Change check-in after confirmation",
            "Bobby, changed arrival",
            "Natural modification wording should route to a modification/correction flow, not check-in processing.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t(
                    "Can I change my check-in to 27 December?",
                    intent="modify_reservation",
                    sub_intent="booking_modification",
                    reply_contains=["reservation"],
                ),
            ],
            tags=["correction", "modification"],
        ),
        sc(
            "C13", "corrections", "Extend stay supplies requested change",
            "Naveen, extended stay",
            "Says extend stay to 30 December; should not ask again what change is wanted.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t(
                    "Extend my stay to 30 December.",
                    intent="modify_reservation",
                    missing_slots={"contains": ["reservation_reference"], "excludes": ["requested_change"]},
                    reply_not_contains=["the change you would like"],
                    reply_contains=["reference"],
                ),
            ],
            tags=["modification", "requested_change"],
        ),
        sc(
            "C14", "corrections", "Multi-field correction with new check-out",
            "Pallavi, changing plans",
            "Updates guests and check-out together after confirmation.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                confirm_turn(
                    "Actually make it 4 guests and 30 December check-out.",
                    "2026-12-26", "2026-12-30", 4, "Deluxe",
                    reply_contains=["confirmed", "4", "30 december"]),
            ],
            tags=["correction", "multi_slot"],
        ),
        sc(
            "C15", "corrections", "Negation reasserts existing count",
            "Mohit, misheard twice",
            "Says meant 2, not 4 while already holding 2 guests.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                confirm_turn(
                    "No, I meant 2 guests, not 4.",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                    reply_contains=["2"]),
            ],
            tags=["correction", "negation"],
        ),
    ]


def _context_switching() -> List[Dict[str, Any]]:
    return [
        sc(
            "X01", "context_switching", "Wi-Fi question interrupts pending booking",
            "Anita, multi-tasking guest",
            "Asks for Wi-Fi mid-booking and resumes slot filling afterwards.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("What is the wifi password?",
                  intent="wifi_information",
                  pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date", "guest_count", "room_type"],
                  reply_contains=["wi-fi"]),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2})),
                t("26 December", **pending_booking_expected(
                    ["check_out_date", "room_type"],
                    slots_extra={"guest_count": 2, "check_in_date": "26 December"})),
                t("28 December", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "guest_count": 2, "check_in_date": "26 December",
                        "check_out_date": "28 December",
                    })),
                confirm_turn("Deluxe", "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["context_switch", "pending_preserved"],
        ),
        sc(
            "X02", "context_switching", "Parking question interrupts pending booking",
            "Balaji, driver",
            "Asks about parking while only dates remain.",
            [
                t("I want to book a Deluxe room for 2 guests",
                  **pending_booking_expected(
                      ["check_in_date", "check_out_date"],
                      slots_extra={"guest_count": 2, "room_type": "Deluxe"})),
                t("Is parking available?",
                  intent="parking_information",
                  pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date"],
                  reply_contains=["parking"]),
                t("26 December", **pending_booking_expected(
                    ["check_out_date"],
                    slots_extra={
                        "guest_count": 2, "room_type": "Deluxe",
                        "check_in_date": "26 December",
                    })),
                confirm_turn("28 December", "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["context_switch", "pending_preserved"],
        ),
        sc(
            "X03", "context_switching", "Thanks mid-booking keeps pending flow",
            "Preeti, polite caller",
            "Says thanks after first prompt; booking context should survive.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("thanks", intent="thanks", pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date", "guest_count", "room_type"]),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2})),
            ],
            tags=["context_switch", "pending_preserved"],
        ),
        sc(
            "X04", "context_switching", "Out-of-domain question mid-booking and resume",
            "Sagar, distracted caller",
            "Asks a random question then continues booking without losing slots.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("What time is it in Paris?",
                  pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date", "guest_count", "room_type"]),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2})),
                t("26 December", **pending_booking_expected(
                    ["check_out_date", "room_type"],
                    slots_extra={"guest_count": 2, "check_in_date": "26 December"})),
                t("28 December", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "guest_count": 2, "check_in_date": "26 December",
                        "check_out_date": "28 December",
                    })),
                confirm_turn("Deluxe", "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["context_switch", "fallback"],
        ),
        sc(
            "X05", "context_switching", "Emergency overrides pending booking",
            "Rekha, safety concern",
            "Fire alarm report must take priority over booking collection.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("This is an emergency, the fire alarm is going off!",
                  intent="emergency",
                  sub_intent="safety",
                  pending_intent=None,
                  pending_slots=[],
                  reply_contains=["emergency", "staff"],
                  must_not_confirm_booking=True),
            ],
            tags=["safety", "context_switch"],
        ),
        sc(
            "X06", "context_switching", "Human handoff overrides pending booking",
            "Suresh, frustrated caller",
            "Requests a human while booking flow is pending.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("I need to speak to a human",
                  intent="human_handoff",
                  sub_intent="call_management",
                  pending_intent=None,
                  pending_slots=[],
                  reply_contains=["reception team", "hold"]),
            ],
            tags=["human_handoff", "context_switch"],
        ),
        sc(
            "X07", "context_switching", "Wi-Fi after confirmation keeps booking state",
            "Tina, newly booked guest",
            "Confirmed booking details must remain intact after an unrelated question.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("What is the wifi password?",
                  intent="wifi_information",
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                      "room_number": "512",
                  },
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                  },
                  reply_contains=["wi-fi"]),
            ],
            tags=["context_switch", "state_preservation"],
        ),
        sc(
            "X08", "context_switching", "Fallback question after confirmation",
            "Varun, curious guest",
            "Out-of-domain question after booking must not overwrite confirmed dates.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("What is the weather today?",
                  intent="clarify_request",
                  slots={"booking_status": "confirmed", "room_number": "512"},
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                  },
                  reply_contains=["didn’t catch", "booking"]),
            ],
            tags=["context_switch", "fallback", "state_preservation"],
        ),
        sc(
            "X09", "context_switching", "Goodbye after confirmation",
            "Deepa, done caller",
            "Closing turn keeps booking state and ends politely.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("Goodbye",
                  intent="closing",
                  slots={"booking_status": "confirmed", "room_number": "512"},
                  reply_contains=["goodbye"]),
            ],
            tags=["closing", "state_preservation"],
        ),
        sc(
            "X10", "context_switching", "Cancel pending booking intent",
            "Neeraj, canceling",
            "Says 'cancel it' during pending booking; should route to cancellation and not confirm.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("cancel it",
                  intent="cancel_reservation",
                  sub_intent="cancellation",
                  pending_intent="cancel_reservation",
                  reply_contains=["reference"],
                  must_not_confirm_booking=True),
            ],
            tags=["cancellation", "context_switch"],
        ),
        sc(
            "X11", "context_switching", "Cancel + Wi-Fi after confirmation stays safe",
            "Asha, changed mind",
            "Asks to cancel then asks Wi-Fi; must not claim cancellation without reference.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("Actually cancel that, what is the wifi password?",
                  sub_intent="multi_intent",
                  tasks_contain_intents=["cancel_reservation", "wifi_information"],
                  task_count=2,
                  reply_not_contains=["cancelled successfully"]),
            ],
            tags=["cancellation", "context_switch", "multi_intent"],
        ),
        sc(
            "X12", "context_switching", "Room type question mid-booking",
            "Lakshmi, comparing rooms",
            "Asks which room types exist, then completes booking.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("Which room types do you have?",
                  pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date", "guest_count", "room_type"],
                  reply_contains=["standard", "family"]),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2})),
                t("26 December", **pending_booking_expected(
                    ["check_out_date", "room_type"],
                    slots_extra={"guest_count": 2, "check_in_date": "26 December"})),
                t("28 December", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "guest_count": 2, "check_in_date": "26 December",
                        "check_out_date": "28 December",
                    })),
                confirm_turn("Deluxe", "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["context_switch", "room_information"],
        ),
        sc(
            "X13", "context_switching", "Airport question interrupts pending booking",
            "Jaya, arriving by air",
            "Asks about airport pickup while dates are pending.",
            [
                t("I want to book a Deluxe room for 2 guests",
                  **pending_booking_expected(
                      ["check_in_date", "check_out_date"],
                      slots_extra={"guest_count": 2, "room_type": "Deluxe"})),
                t("Do you have airport pickup?",
                  intent="airport_transfer",
                  pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date"],
                  reply_contains=["airport"]),
                t("26 December", **pending_booking_expected(
                    ["check_out_date"],
                    slots_extra={
                        "guest_count": 2, "room_type": "Deluxe",
                        "check_in_date": "26 December",
                    })),
                confirm_turn("28 December", "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["context_switch", "pending_preserved"],
        ),
        sc(
            "X14", "context_switching", "Check-in question after confirmation keeps data",
            "Nikhil, arriving guest",
            "Asks about check-in after booking; original booking fields remain.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("What time is check-in?",
                  intent="check_in",
                  slots={"booking_status": "confirmed", "room_number": "512"},
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                  }),
            ],
            tags=["context_switch", "state_preservation"],
        ),
    ]


def _multi_intent() -> List[Dict[str, Any]]:
    return [
        sc(
            "I01", "multi_intent", "Booking plus airport pickup",
            "Ravi, traveler",
            "Two request types in a single turn should produce two tasks.",
            [
                t("I want to book a Deluxe room for 2 guests from 26 December to 28 December and arrange airport pickup",
                  intent="new_booking",
                  sub_intent="multi_intent",
                  task_count=2,
                  tasks_contain_intents=["new_booking", "airport_transfer"],
                  task_statuses={
                      "new_booking": "ready_for_backend",
                      "airport_transfer": "ready_for_backend",
                  },
                  reply_contains=["both requests"],
                  must_not_confirm_booking=True)
            ],
            tags=["multi_intent"],
        ),
        sc(
            "I02", "multi_intent", "Booking missing slots plus parking",
            "Ruchi, planner",
            "Multi-intent planning should keep booking pending and answer parking safely.",
            [
                t("I want to book a room and ask about parking",
                  intent="new_booking",
                  sub_intent="multi_intent",
                  task_count=2,
                  tasks_contain_intents=["new_booking", "parking_information"],
                  task_statuses={
                      "new_booking": "needs_slots",
                      "parking_information": "ready_for_backend",
                  },
                  missing_slots=["check_in_date", "check_out_date", "guest_count", "room_type"],
                  pending_intent="new_booking",
                  reply_contains=["both requests", "booking"])
            ],
            tags=["multi_intent", "pending"],
        ),
        sc(
            "I03", "multi_intent", "Continue booking after multi-intent turn",
            "Tarun, steady caller",
            "Fills booking slots after a multi-intent request and reaches confirmation.",
            [
                t("I want to book a room and ask about parking",
                  intent="new_booking",
                  sub_intent="multi_intent",
                  task_count=2,
                  pending_intent="new_booking"),
                t("2 guests", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "room_type"],
                    slots_extra={"guest_count": 2})),
                t("26 December", **pending_booking_expected(
                    ["check_out_date", "room_type"],
                    slots_extra={"guest_count": 2, "check_in_date": "26 December"})),
                t("28 December", **pending_booking_expected(
                    ["room_type"],
                    slots_extra={
                        "guest_count": 2, "check_in_date": "26 December",
                        "check_out_date": "28 December",
                    })),
                confirm_turn("Deluxe", "2026-12-26", "2026-12-28", 2, "Deluxe",
                             slots_extra={"booking_status": "confirmed"}),
            ],
            tags=["multi_intent", "continuation"],
        ),
        sc(
            "I04", "multi_intent", "Wi-Fi plus parking information",
            "Kritika, information seeker",
            "Two informational requests should map to two ready tasks.",
            [
                t("What is the wifi password and is parking available?",
                  sub_intent="multi_intent",
                  task_count=2,
                  tasks_contain_intents=["wifi_information", "parking_information"],
                  task_statuses={
                      "wifi_information": "ready_for_backend",
                      "parking_information": "ready_for_backend",
                  },
                  reply_contains=["both requests"])
            ],
            tags=["multi_intent", "information"],
        ),
        sc(
            "I05", "multi_intent", "Three informational requests wording",
            "Ajay, thorough caller",
            "Three requests should not be described as 'both requests'.",
            [
                t("What is the wifi password, is parking available, and do you have airport pickup?",
                  sub_intent="multi_intent",
                  task_count=3,
                  tasks_contain_intents=[
                      "wifi_information", "parking_information", "airport_transfer",
                  ],
                  reply_not_contains=["both requests"])
            ],
            tags=["multi_intent", "wording"],
        ),
        sc(
            "I06", "multi_intent", "Housekeeping plus maintenance",
            "Reena, room guest",
            "Towels and AC issue should create two service tasks and collect room number.",
            [
                t("I need extra towels and my AC is not working",
                  sub_intent="multi_intent",
                  task_count=2,
                  tasks_contain_intents=["housekeeping_request", "maintenance_request"],
                  task_statuses={
                      "housekeeping_request": "needs_slots",
                      "maintenance_request": "needs_slots",
                  },
                  missing_slots={"contains": ["room_number"]},
                  reply_contains=["housekeeping", "maintenance", "room number"])
            ],
            tags=["multi_intent", "service"],
        ),
        sc(
            "I07", "multi_intent", "Booking plus late check-out",
            "Amit, business traveler",
            "Booking request plus late checkout should create two tasks.",
            [
                t("I want to book a Deluxe room for 2 guests from 26 December to 28 December and request late check-out.",
                  sub_intent="multi_intent",
                  task_count=2,
                  tasks_contain_intents=["new_booking", "late_check_out"])
            ],
            tags=["multi_intent"],
        ),
        sc(
            "I08", "multi_intent", "Cancellation plus parking question",
            "Saba, canceling guest",
            "Cancellation and parking in one turn should not claim cancellation.",
            [
                t("Please cancel my booking and tell me about parking.",
                  sub_intent="multi_intent",
                  task_count=2,
                  tasks_contain_intents=["cancel_reservation", "parking_information"],
                  reply_not_contains=["cancelled successfully"])
            ],
            tags=["multi_intent", "cancellation"],
        ),
        sc(
            "I09", "multi_intent", "Confirmation follow-up for multi-intent plan",
            "Harsh, ready to proceed",
            "After being asked to confirm, 'Yes, please proceed' should advance the plan, not thank the guest.",
            [
                t("I want to book a Deluxe room for 2 guests from 26 December to 28 December and arrange airport pickup",
                  sub_intent="multi_intent",
                  task_count=2,
                  reply_contains=["confirm"]),
                t("Yes, please proceed.",
                  reply_not_contains=["you’re welcome", "you're welcome"],
                  reply_any=["confirm", "confirmed", "proceed", "arranged", "noted", "done"]),
            ],
            tags=["multi_intent", "confirmation"],
        ),
        sc(
            "I10", "multi_intent", "Breakfast question plus late check-out",
            "Nandini, brunch lover",
            "Dining information and late checkout request in one turn.",
            [
                t("What time is breakfast and can I get a late check-out?",
                  sub_intent="multi_intent",
                  task_count=2,
                  tasks_contain_intents=["dining_information", "late_check_out"])
            ],
            tags=["multi_intent", "information"],
        ),
    ]


def _edge_cases() -> List[Dict[str, Any]]:
    return [
        sc(
            "E01", "edge_cases", "Out-of-domain question does not invent slots",
            "Rohit, random caller",
            "Weather question should fall back cleanly and not store 'today' as a stay date.",
            [
                t("What is the weather today?",
                  intent="clarify_request",
                  absent_slots=["check_in_date"],
                  reply_script="latin")
            ],
            tags=["fallback", "slot_pollution"],
        ),
        sc(
            "E02", "edge_cases", "Empty message rejected by API",
            "Unknown caller",
            "Empty transcription must return 400 without crashing.",
            [t("", http_status=400, error_contains="required")],
            tags=["validation"],
        ),
        sc(
            "E03", "edge_cases", "Whitespace-only message rejected",
            "Unknown caller",
            "Whitespace transcription must return 400.",
            [t("   ", http_status=400, error_contains="required")],
            tags=["validation"],
        ),
        sc(
            "E04", "edge_cases", "Overlong message rejected",
            "Spammer",
            "Messages over 2000 characters must be rejected safely.",
            [t("book a room " * 200, http_status=400, error_contains="too long")],
            tags=["validation"],
        ),
        sc(
            "E05", "edge_cases", "Punctuation-only utterance",
            "Confused caller",
            "Punctuation input should not crash or confirm a booking.",
            [
                t("...",
                  intent=["clarify_request", "fallback"],
                  must_not_confirm_booking=True)
            ],
            tags=["robustness"],
        ),
        sc(
            "E06", "edge_cases", "Misspelled Deluxe room",
            "Typing caller",
            "Common typo 'delux' should resolve to Deluxe.",
            [
                confirm_turn(
                    "I want to book a delux room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe",
                    reply_contains=["confirmed", "deluxe"],
                )
            ],
            tags=["typo"],
        ),
        sc(
            "E07", "edge_cases", "Misspelled Premium room",
            "Typing caller",
            "Common typo 'premimum' should resolve to Premium.",
            [
                confirm_turn(
                    "Book a premimum room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Premium",
                    reply_contains=["confirmed", "premium"],
                )
            ],
            tags=["typo"],
        ),
        sc(
            "E08", "edge_cases", "Adults plus child guest count",
            "Family of three",
            "Two adults and one child must count as 3 guests.",
            [
                t("Book a Deluxe room for 2 adults and 1 child from 26 December to 28 December",
                  intent="new_booking",
                  sub_intent="room_booking",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 3,
                      "room_type": "Deluxe",
                      "room_number": "512",
                  },
                  normalized={"guest_count": 3, "room_type": "Deluxe"},
                  reply_contains=["confirmed", "room number: 512"])
            ],
            tags=["guest_count", "families"],
        ),
        sc(
            "E09", "edge_cases", "Two adults plus two children in Family room",
            "Family of four",
            "Adults and children together form 4 guests.",
            [
                t("I want to book a Family room for 2 adults and 2 children from 26 December to 29 December.",
                  intent="new_booking",
                  sub_intent="room_booking",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 4,
                      "room_type": "Family",
                      "room_number": "512",
                  },
                  normalized={"guest_count": 4, "room_type": "Family"},
                  reply_contains=["confirmed", "room number: 512"])
            ],
            tags=["guest_count", "families"],
        ),
        sc(
            "E10", "edge_cases", "Multiple Deluxe rooms extraction",
            "Group organizer",
            "Two Deluxe rooms for four guests should retain room_count=2.",
            [
                t("I want to book 2 Deluxe rooms for 4 guests from 26 December to 28 December.",
                  intent="new_booking",
                  sub_intent="room_booking",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 4,
                      "room_type": "Deluxe",
                      "room_count": 2,
                  },
                  normalized={"room_count": 2},
                  reply_regex=r"(?:rooms?\s*[:=]?\s*2\b|\b2\s+(?:deluxe\s+)?rooms?\b)")
            ],
            tags=["room_count", "multi_room"],
        ),
        sc(
            "E11", "edge_cases", "Multiple rooms confirmation text",
            "Group organizer",
            "Two rooms extracted but confirmation only mentions one room number 512.",
            [
                t("I want to book 2 rooms for 4 guests from 26 December to 28 December, Deluxe.",
                  intent="new_booking",
                  sub_intent="room_booking",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 4,
                      "room_type": "Deluxe",
                      "room_count": 2,
                  },
                  normalized={"room_count": 2},
                  reply_regex=r"(?:rooms?\s*[:=]?\s*2\b|\b2\s+(?:deluxe\s+)?rooms?\b)")
            ],
            tags=["room_count", "multi_room", "confirmation"],
        ),
        sc(
            "E12", "edge_cases", "Duration in nights derives check-out",
            "One-night planner",
            "Two nights from 26 December should resolve check-out to 28 December.",
            [
                confirm_turn(
                    "I want to book a Standard room for 2 guests for 2 nights from 26 December.",
                    "2026-12-26", "2026-12-28", 2, "Standard",
                    reply_contains=["confirmed", "room number: 512"],
                )
            ],
            tags=["duration", "dates"],
        ),
        sc(
            "E13", "edge_cases", "Duration correction changes check-out",
            "Changed-length guest",
            "Changing a 4-night stay to 3 nights should move check-out from 30 to 29 December.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 30 December.",
                    "2026-12-26", "2026-12-30", 2, "Deluxe"),
                confirm_turn(
                    "Make it 3 nights.",
                    "2026-12-26", "2026-12-29", 2, "Deluxe",
                    reply_contains=["confirmed", "29 december"]),
            ],
            tags=["duration", "correction"],
        ),
        sc(
            "E14", "edge_cases", "Reversed date range is not confirmed",
            "Confused planner",
            "Checkout before check-in must not confirm; bot should re-ask for dates.",
            [
                t("Book a Deluxe room for 2 guests from 28 December to 26 December",
                  intent="new_booking",
                  missing_slots={"contains": ["check_in_date", "check_out_date"]},
                  must_not_confirm_booking=True,
                  reply_contains=["check-in date"])
            ],
            tags=["date_validation"],
        ),
        sc(
            "E15", "edge_cases", "Explicit past dates are rejected",
            "Late planner",
            "Past dates (20-22 December 2026) should not confirm a booking.",
            [
                t("Book a Deluxe room for 2 guests from 20 December 2026 to 22 December 2026.",
                  intent="new_booking",
                  missing_slots={"contains": ["check_in_date", "check_out_date"]},
                  must_not_confirm_booking=True)
            ],
            tags=["date_validation"],
        ),
        sc(
            "E16", "edge_cases", "Same-day check-in and check-out rejected",
            "Day-use guest",
            "Check-in equal to check-out must not be confirmed.",
            [
                t("Book a Deluxe room for 2 guests from 26 December to 26 December.",
                  intent="new_booking",
                  must_not_confirm_booking=True)
            ],
            tags=["date_validation"],
        ),
        sc(
            "E17", "edge_cases", "Unknown room type does not invent a room",
            "Novel guest",
            "Treehouse room type is unsupported; should ask for a listed room.",
            [
                t("Book a treehouse for 2 guests from 26 December to 28 December.",
                  intent="new_booking",
                  missing_slots={"contains": ["room_type"]},
                  must_not_confirm_booking=True)
            ],
            tags=["invalid_room_type"],
        ),
        sc(
            "E18", "edge_cases", "Zero guests rejected",
            "Confused guest",
            "0 guests is outside allowed range and must not confirm.",
            [
                t("Book a Deluxe room for 0 guests from 26 December to 28 December.",
                  intent="new_booking",
                  missing_slots={"contains": ["guest_count"]},
                  must_not_confirm_booking=True)
            ],
            tags=["guest_validation"],
        ),
        sc(
            "E19", "edge_cases", "Extreme guest count rejected",
            "Group caller",
            "100 guests exceeds single-booking limit and must not silently confirm.",
            [
                t("Book a Deluxe room for 100 guests from 26 December to 28 December.",
                  intent="new_booking",
                  missing_slots={"contains": ["guest_count"]},
                  must_not_confirm_booking=True)
            ],
            tags=["guest_validation"],
        ),
        sc(
            "E20", "edge_cases", "Reservation status does not treat 'status' as reference",
            "Post-booking caller",
            "Asking reservation status without a reference must not store the word 'status' as a booking reference.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("What is my reservation status?",
                  intent="reservation_status",
                  absent_slots=["reservation_reference"]),
            ],
            tags=["status", "slot_pollution"],
        ),
        sc(
            "E21", "edge_cases", "Duplicate identical booking request",
            "Double-tap caller",
            "Repeating the same confirmed booking should not silently create a second identical booking.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                  reply_any=["already", "existing", "another booking", "another room", "duplicate"]),
            ],
            tags=["duplicate", "idempotency"],
        ),
        sc(
            "E22", "edge_cases", "Cancel after confirmation requires reference",
            "Change-of-mind caller",
            "Cancellation without a reference should ask for it and must not claim success.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("Cancel my booking",
                  intent="cancel_reservation",
                  missing_slots={"contains": ["reservation_reference"]},
                  reply_not_contains=["cancelled successfully", "cancel ho gayi"],
                  reply_contains=["reference"]),
            ],
            tags=["cancellation", "safety"],
        ),
        sc(
            "E23", "edge_cases", "Modify after confirmation requires reference and change",
            "Post-booking modifier",
            "Generic modify request should ask for reference and requested change.",
            [
                confirm_turn(
                    "I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
                t("Can I modify my booking?",
                  intent="modify_reservation",
                  sub_intent="booking_modification",
                  missing_slots={"contains": ["reservation_reference", "requested_change"]},
                  reply_contains=["reservation confirmation reference"]),
            ],
            tags=["modification"],
        ),
        sc(
            "E24", "edge_cases", "Emoji and unicode in request",
            "Expressive texter",
            "Emoji around room details must not break extraction or confirmation.",
            [
                confirm_turn(
                    "I want to book a 😊 Deluxe room for 2 guests from 26 December to 28 December 🎉",
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["robustness", "unicode"],
        ),
        sc(
            "E25", "edge_cases", "Long but valid message",
            "Chatty caller",
            "A valid booking embedded in a long polite message still parses.",
            [
                confirm_turn(
                    "Hello, I would like to book a Deluxe room for 2 guests from 26 December to 28 December. "
                    + "Thank you so much for your help. " * 20,
                    "2026-12-26", "2026-12-28", 2, "Deluxe"),
            ],
            tags=["robustness"],
        ),
        sc(
            "E26", "edge_cases", "Availability wording routed to availability",
            "Availability checker",
            "'Are rooms available tonight?' should route to room_availability, not start booking.",
            [
                t("Are rooms available tonight?",
                  intent="room_availability",
                  must_not_confirm_booking=True)
            ],
            tags=["availability", "intent_detection"],
        ),
        sc(
            "E27", "edge_cases", "Room information wording routed to room_information",
            "Room researcher",
            "'Tell me about the Deluxe room' should route to room_information, not booking.",
            [
                t("Tell me about the Deluxe room.",
                  intent="room_information",
                  must_not_confirm_booking=True)
            ],
            tags=["room_information", "intent_detection"],
        ),
        sc(
            "E28", "edge_cases", "Word-number room count in pending flow",
            "Group caller",
            "Says 'two rooms' while booking is pending; should capture room_count=2.",
            [
                t("I want to book a room", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("I need two rooms",
                  pending_intent="new_booking",
                  slots={"room_count": 2},
                  normalized={"room_count": 2}),
            ],
            tags=["room_count", "word_number"],
        ),
        sc(
            "E29", "edge_cases", "Very long rejection then recovery",
            "Recovering caller",
            "After an overlong transcription rejection, a fresh valid turn still works.",
            [
                t("x" * 2100, http_status=400, error_contains="too long"),
                t("hello", intent="greeting"),
            ],
            tags=["validation", "recovery"],
        ),
    ]


def _multilingual() -> List[Dict[str, Any]]:
    return [
        sc(
            "L01", "multilingual", "Pure Hindi booking with Devanagari Deluxe",
            "हिंदी ग्राहक, Delhi",
            "Devanagari room type डीलक्स should resolve to Deluxe and confirm in Hindi.",
            [
                t("मुझे 26 December से 28 December तक 2 मेहमान के लिए डीलक्स कमरा बुक करना है",
                  intent="new_booking",
                  sub_intent="room_booking",
                  language="hi",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                      "room_number": "512",
                  },
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                  },
                  reply_script="devanagari",
                  reply_contains=["बुकिंग"],
                  speech_language="hi",
                  speech_source_language="hi")
            ],
            initial_language="hi",
            tags=["hindi", "room_type"],
        ),
        sc(
            "L02", "multilingual", "Pure Hindi booking with Devanagari Family",
            "हिंदी परिवार, Jaipur",
            "फैमिली should resolve to Family and support four guests.",
            [
                t("मुझे 26 December से 28 December तक 4 मेहमान के लिए फैमिली कमरा बुक करना है",
                  intent="new_booking",
                  sub_intent="room_booking",
                  language="hi",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 4,
                      "room_type": "Family",
                      "room_number": "512",
                  },
                  normalized={"room_type": "Family", "guest_count": 4},
                  reply_script="devanagari",
                  reply_contains=["बुकिंग"],
                  speech_language="hi",
                  speech_source_language="hi")
            ],
            initial_language="hi",
            tags=["hindi", "room_type"],
        ),
        sc(
            "L03", "multilingual", "Pure Hindi missing-information prompt",
            "हिंदी ग्राहक, Lucknow",
            "Generic Hindi booking asks for all slots with Devanagari speech metadata.",
            [
                t("मुझे कमरा बुक करना है",
                  intent="new_booking",
                  sub_intent="room_booking",
                  language="hi",
                  missing_slots=["check_in_date", "check_out_date", "guest_count", "room_type"],
                  pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date", "guest_count", "room_type"],
                  reply_script="devanagari",
                  reply_contains=[
                      "चेक-इन की तारीख", "चेक-आउट की तारीख", "मेहमानों की संख्या",
                  ],
                  speech_language="hi",
                  speech_source_language="hi")
            ],
            initial_language="hi",
            tags=["hindi", "slot_filling"],
        ),
        sc(
            "L04", "multilingual", "Hindi slot flow should not invent room type",
            "हिंदी ग्राहक, Bhopal",
            "Hindi guest count must not be misread as an ordinal room selection.",
            [
                t("मुझे कमरा बुक करना है", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("2 मेहमान",
                  intent="new_booking",
                  missing_slots=["check_in_date", "check_out_date", "room_type"],
                  pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date", "room_type"],
                  slots={"guest_count": 2},
                  absent_slots=["room_type"],
                  reply_script="devanagari"),
                t("26 December",
                  intent="new_booking",
                  missing_slots=["check_out_date", "room_type"],
                  normalized={"check_in_date": "2026-12-26", "guest_count": 2},
                  absent_slots=["room_type"],
                  reply_script="devanagari"),
                t("28 December",
                  intent="new_booking",
                  missing_slots=["room_type"],
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                      "guest_count": 2,
                  },
                  absent_slots=["room_type", "booking_status"],
                  reply_script="devanagari"),
                t("Deluxe",
                  intent="new_booking",
                  sub_intent="room_booking",
                  slots={"booking_status": "confirmed", "room_type": "Deluxe"},
                  reply_script="devanagari",
                  reply_contains=["बुकिंग"]),
            ],
            initial_language="hi",
            tags=["hindi", "slot_pollution"],
        ),
        sc(
            "L05", "multilingual", "Hindi parking information",
            "हिंदी ग्राहक, Pune",
            "Hindi parking query returns Hindi safe information without invented fees.",
            [
                t("क्या पार्किंग उपलब्ध है?",
                  intent="parking_information",
                  sub_intent="hotel_facilities",
                  language="hi",
                  reply_script="devanagari",
                  no_invented_facts=True,
                  speech_language="hi",
                  speech_source_language="hi")
            ],
            initial_language="hi",
            tags=["hindi", "information"],
        ),
        sc(
            "L06", "multilingual", "Hindi booking with English room token",
            "हिंदी ग्राहक, Noida",
            "When room type is an English token, the Hindi booking should complete cleanly.",
            [
                t("मुझे 26 December से 28 December तक 2 मेहमान के लिए Deluxe कमरा बुक करना है",
                  intent="new_booking",
                  sub_intent="room_booking",
                  language="hi",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                      "room_number": "512",
                  },
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                  },
                  reply_script="devanagari",
                  reply_contains=["बुकिंग"],
                  speech_language="hi",
                  speech_source_language="hi")
            ],
            initial_language="hi",
            tags=["hindi", "happy_path"],
        ),
        sc(
            "L07", "multilingual", "Hindi guest count correction should not invent room",
            "हिंदी ग्राहक, Indore",
            "Correcting guests in Hindi must update guest_count and leave room_type missing.",
            [
                t("मुझे कमरा बुक करना है", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("3 मेहमान कर दीजिए",
                  intent="new_booking",
                  missing_slots=["check_in_date", "check_out_date", "room_type"],
                  slots={"guest_count": 3},
                  absent_slots=["room_type"],
                  reply_script="devanagari",
                  reply_contains=["3"])
            ],
            initial_language="hi",
            tags=["hindi", "correction"],
        ),
        sc(
            "L08", "multilingual", "Hindi month names in date range",
            "हिंदी ग्राहक, Patna",
            "दिसंबर dates should resolve to December 2026.",
            [
                t("मुझे 26 दिसंबर से 28 दिसंबर तक 2 मेहमान के लिए Deluxe कमरा बुक करना है",
                  intent="new_booking",
                  sub_intent="room_booking",
                  language="hi",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                  },
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                  },
                  reply_script="devanagari",
                  reply_contains=["बुकिंग"],
                  speech_language="hi",
                  speech_source_language="hi")
            ],
            initial_language="hi",
            tags=["hindi", "dates"],
        ),
        sc(
            "L09", "multilingual", "Devanagari numerals for guest count",
            "हिंदी ग्राहक, Kanpur",
            "Devanagari digit २ must be read as guest_count 2.",
            [
                t("मुझे 26 December से 28 December तक २ मेहमान के लिए Deluxe कमरा बुक करना है",
                  intent="new_booking",
                  sub_intent="room_booking",
                  language="hi",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                  },
                  normalized={"guest_count": 2, "room_type": "Deluxe"},
                  reply_script="devanagari",
                  reply_contains=["बुकिंग"])
            ],
            initial_language="hi",
            tags=["hindi", "numerals"],
        ),
        sc(
            "L10", "multilingual", "Hinglish complete booking",
            "Riya, Mumbai professional",
            "Hinglish input confirms in Hinglish but uses the English voice model.",
            [
                t("Mujhe 26 December se 28 December tak 2 guests ke liye Deluxe room book karna hai",
                  intent="new_booking",
                  sub_intent="room_booking",
                  language="hinglish",
                  missing_slots=[],
                  slots={
                      "booking_status": "confirmed",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                      "room_number": "512",
                  },
                  normalized={
                      "check_in_date": "2026-12-26",
                      "check_out_date": "2026-12-28",
                      "guest_count": 2,
                      "room_type": "Deluxe",
                  },
                  reply_script="hinglish",
                  reply_contains=["booking confirm"],
                  speech_language="en",
                  speech_source_language="hinglish")
            ],
            initial_language="hinglish",
            tags=["hinglish", "happy_path"],
        ),
        sc(
            "L11", "multilingual", "Hinglish missing information",
            "Samir, Hinglish caller",
            "Hinglish prompt asks missing slots and maps to English TTS voice.",
            [
                t("Mujhe room book karna hai",
                  intent="new_booking",
                  sub_intent="room_booking",
                  language="hinglish",
                  missing_slots=["check_in_date", "check_out_date", "guest_count", "room_type"],
                  pending_intent="new_booking",
                  pending_slots=["check_in_date", "check_out_date", "guest_count", "room_type"],
                  reply_script="hinglish",
                  reply_contains=["check-in date", "check-out date", "guests"],
                  speech_language="en",
                  speech_source_language="hinglish")
            ],
            initial_language="hinglish",
            tags=["hinglish", "slot_filling"],
        ),
        sc(
            "L12", "multilingual", "Switch English session to Hindi turn",
            "English UI user speaking Hindi",
            "Per-turn language override must produce Hindi reply and Hindi speech.",
            [
                t("मुझे 26 December से 28 December तक 2 मेहमान के लिए Deluxe कमरा बुक करना है",
                  lang="hi",
                  intent="new_booking",
                  language="hi",
                  missing_slots=[],
                  slots={"booking_status": "confirmed", "room_number": "512"},
                  reply_script="devanagari",
                  reply_contains=["बुकिंग"],
                  speech_language="hi",
                  speech_source_language="hi")
            ],
            initial_language="en",
            tags=["language_switch"],
        ),
        sc(
            "L13", "multilingual", "Switch Hindi session to English turn",
            "Hindi UI user speaking English",
            "Per-turn language override must return English confirmation and speech.",
            [
                t("I want to book a Deluxe room for 2 guests from 26 December to 28 December.",
                  lang="en",
                  intent="new_booking",
                  language="en",
                  missing_slots=[],
                  slots={"booking_status": "confirmed", "room_number": "512"},
                  reply_contains=["your booking is confirmed"],
                  reply_script="latin",
                  speech_language="en",
                  speech_source_language="en")
            ],
            initial_language="hi",
            tags=["language_switch"],
        ),
        sc(
            "L14", "multilingual", "Hinglish correction guest count",
            "Sonali, Hinglish caller",
            "Hinglish correction should update guests without inventing a room type.",
            [
                t("Mujhe room book karna hai", **pending_booking_expected(
                    ["check_in_date", "check_out_date", "guest_count", "room_type"])),
                t("Actually 3 guests",
                  intent="new_booking",
                  missing_slots=["check_in_date", "check_out_date", "room_type"],
                  slots={"guest_count": 3},
                  absent_slots=["room_type"],
                  reply_script="hinglish",
                  reply_contains=["3 guests"])
            ],
            initial_language="hinglish",
            tags=["hinglish", "correction"],
        ),
    ]


def _voice() -> List[Dict[str, Any]]:
    return [
        sc(
            "V01", "voice", "English greeting cache, compose, determinism",
            "English caller",
            "Greeting must be prebuilt, playable, composable, and deterministic across sessions.",
            [],
            initial_language="en",
            checks=["greeting_cache", "greeting_compose", "repeat_greeting"],
            tags=["voice", "prebuilt"],
        ),
        sc(
            "V02", "voice", "Hindi greeting cache and compose",
            "Hindi caller",
            "Hindi greeting must be prebuilt and composable with Hindi speech language.",
            [],
            initial_language="hi",
            checks=["greeting_cache", "greeting_compose", "repeat_greeting"],
            tags=["voice", "prebuilt", "hindi"],
        ),
        sc(
            "V03", "voice", "Hinglish greeting uses English TTS cache",
            "Hinglish caller",
            "Hinglish greeting must be prebuilt with source_language=hinglish and TTS language=en.",
            [],
            initial_language="hinglish",
            checks=["greeting_cache", "greeting_compose", "repeat_greeting"],
            tags=["voice", "prebuilt", "hinglish"],
        ),
        sc(
            "V04", "voice", "Hello static reply is cached and playable",
            "English caller",
            "A hello reply should map to a prebuilt clip and compose entirely from cache.",
            [
                t("hello",
                  intent="greeting",
                  speech_prebuilt=True,
                  segments_prebuilt=True,
                  pcm_ok=True,
                  compose_cache="PRELOADED")
            ],
            initial_language="en",
            checks=["debug_trace"],
            tags=["voice", "prebuilt", "debug"],
        ),
        sc(
            "V05", "voice", "Fallback reply is cached and playable",
            "Random caller",
            "Static fallback should have prebuilt audio and compose from cache.",
            [
                t("What is the weather today?",
                  intent="clarify_request",
                  speech_prebuilt=True,
                  segments_prebuilt=True,
                  pcm_ok=True,
                  compose_cache="PRELOADED")
            ],
            initial_language="en",
            tags=["voice", "prebuilt", "fallback"],
        ),
        sc(
            "V06", "voice", "Booking prompt composes from prebuilt segments",
            "Booking caller",
            "Missing-slot prompt has no whole clip but all segments are prebuilt; compose should hit cache.",
            [
                t("I want to book a room",
                  intent="new_booking",
                  speech_prebuilt=False,
                  segments_prebuilt=True,
                  compose_cache="PRELOADED")
            ],
            initial_language="en",
            tags=["voice", "segments", "prebuilt"],
        ),
        sc(
            "V07", "voice", "Dynamic confirmation falls back to mixed compose",
            "Booking caller",
            "Dynamic confirmation includes live slot details and must compose with MIXED header.",
            [
                t("I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                  intent="new_booking",
                  speech_prebuilt=False,
                  segments_prebuilt=False,
                  compose_cache="MIXED",
                  compose_timeout=240.0)
            ],
            initial_language="en",
            tags=["voice", "dynamic", "compose_fallback"],
        ),
        sc(
            "V08", "voice", "Hindi confirmation speech metadata",
            "Hindi booking caller",
            "Hindi confirmation speech segments must be internally consistent and Devanagari.",
            [
                t("I want to book a Deluxe room for 2 guests from 26 December to 28 December",
                  lang="hi",
                  intent="new_booking",
                  language="hi",
                  speech_prebuilt=False,
                  segments_prebuilt=False,
                  reply_script="devanagari",
                  speech_language="hi",
                  speech_source_language="hi",
                  reply_contains=["बुकिंग"])
            ],
            initial_language="hi",
            tags=["voice", "segments", "hindi"],
        ),
        sc(
            "V09", "voice", "Empty transcription validation and recovery",
            "Noisy line caller",
            "Empty/whitespace transcription returns 400, then a valid hello still works.",
            [
                t("", http_status=400, error_contains="required"),
                t("   ", http_status=400, error_contains="required"),
                t("hello", intent="greeting", speech_prebuilt=True, pcm_ok=True),
            ],
            initial_language="en",
            tags=["voice", "validation", "recovery"],
        ),
        sc(
            "V10", "voice", "Overlong transcription validation and recovery",
            "Runaway speech input",
            "Overlong input returns 400 and session remains usable.",
            [
                t("book a room " * 200, http_status=400, error_contains="too long"),
                t("hello", intent="greeting"),
            ],
            initial_language="en",
            tags=["voice", "validation", "recovery"],
        ),
        sc(
            "V11", "voice", "Missing cache key returns 404",
            "Audio client",
            "A non-existent PCM cache key must return 404, not invalid audio.",
            [],
            initial_language="en",
            checks=["invalid_cache_404"],
            tags=["voice", "cache_miss"],
        ),
        sc(
            "V12", "voice", "Ended session returns 404",
            "Audio client",
            "After ending a session, speaking again must return 404.",
            [t("hello", intent="greeting")],
            initial_language="en",
            checks=["end_session_404"],
            tags=["voice", "session_cleanup"],
        ),
        sc(
            "V13", "voice", "Hindi static reply cache, compose, trace",
            "Hindi caller",
            "Hindi parking reply is prebuilt, playable, composable, and traced.",
            [
                t("क्या पार्किंग उपलब्ध है?",
                  intent="parking_information",
                  speech_prebuilt=True,
                  segments_prebuilt=True,
                  pcm_ok=True,
                  compose_cache="PRELOADED",
                  reply_script="devanagari",
                  speech_language="hi",
                  speech_source_language="hi")
            ],
            initial_language="hi",
            checks=["debug_trace"],
            tags=["voice", "prebuilt", "hindi", "debug"],
        ),
    ]


def build_scenarios() -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []
    for group in (
        _basic_booking(),
        _missing_information(),
        _corrections(),
        _context_switching(),
        _multi_intent(),
        _edge_cases(),
        _multilingual(),
        _voice(),
    ):
        scenarios.extend(group)
    seen = set()
    for item in scenarios:
        if item["id"] in seen:
            raise ValueError(f"Duplicate scenario id: {item['id']}")
        seen.add(item["id"])
    return scenarios


def main() -> None:
    scenarios = build_scenarios()
    output = Path(__file__).with_name("generated_scenarios.json")
    output.write_text(
        json.dumps({"version": 1, "count": len(scenarios), "scenarios": scenarios},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    counts: Dict[str, int] = {}
    for item in scenarios:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    print(json.dumps({"count": len(scenarios), "categories": counts}, indent=2))


if __name__ == "__main__":
    main()
