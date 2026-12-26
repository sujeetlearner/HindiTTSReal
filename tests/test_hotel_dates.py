import os
import sys

WEBAPP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "webapp")
if WEBAPP not in sys.path:
    sys.path.append(WEBAPP)

from hotel_dates import (  # noqa: E402
    extract_hotel_date_roles,
    extract_hotel_dates,
)


def test_month_name_and_ordinal_dates():
    assert extract_hotel_dates(
        "Check in on 20th December and check out on 22nd December"
    ) == ["20th December", "22nd December"]
    assert extract_hotel_dates("20th of December 2026") == [
        "20th of December 2026"]
    assert extract_hotel_dates("December 20th, 2026") == [
        "December 20th, 2026"]


def test_date_ranges_share_the_month():
    assert extract_hotel_dates(
        "Book from 25th to 27th December for 2 guests"
    ) == ["25th December", "27th December"]
    assert extract_hotel_dates(
        "Book from the 25th to the 27th of December 2026"
    ) == ["25th December 2026", "27th December 2026"]
    assert extract_hotel_dates("Book December 25th to 27th, 2026") == [
        "December 25th 2026", "December 27th 2026"]
    assert extract_hotel_dates("20th December to 22nd") == [
        "20th December", "22nd December"]


def test_numeric_and_relative_dates():
    assert extract_hotel_dates("25.12.2026 to 27.12.2026") == [
        "25.12.2026", "27.12.2026"]
    assert extract_hotel_dates("20/12/2026 to 22/12/2026") == [
        "20/12/2026", "22/12/2026"]
    assert extract_hotel_dates(
        "Check in tomorrow, check out the day after tomorrow"
    ) == ["tomorrow", "day after tomorrow"]
    assert extract_hotel_dates("next Friday") == ["next Friday"]
    assert extract_hotel_dates("fifteenth of next month") == [
        "fifteenth of next month"]
    assert extract_hotel_dates("15th of next month") == [
        "15th of next month"]
    assert extract_hotel_dates("fifteenth of December") == [
        "fifteenth of December"]


def test_check_in_and_check_out_share_trailing_month():
    assert extract_hotel_dates(
        "Check in on the 20th and check out on the 22nd of December"
    ) == ["20 December", "22 December"]


def test_labeled_date_roles_keep_check_in_and_check_out():
    reversed_roles = extract_hotel_date_roles(
        "check out on 17th nov and check in on 15th nov")
    assert reversed_roles["check_in_date"] == "15th nov"
    assert reversed_roles["check_out_date"] == "17th nov"
    labeled = extract_hotel_date_roles(
        "I would check in on 15th nov, leave on 17th nov")
    assert labeled == {
        "dates": ["15th nov", "17th nov"],
        "check_in_date": "15th nov",
        "check_out_date": "17th nov",
        "labeled": True,
    }
    default_roles = extract_hotel_date_roles("15th nov to 17th nov")
    assert default_roles["check_in_date"] == "15th nov"
    assert default_roles["check_out_date"] == "17th nov"


def test_checking_label_and_later_duration_roles():
    result = extract_hotel_date_roles(
        "I would like to choose family one and my checking would be "
        "tomorrow at check out would be around 5 days later")
    assert result["dates"] == ["tomorrow", "5 days later"]
    assert result["check_in_date"] == "tomorrow"
    assert result["check_out_date"] == "5 days later"
    assert result["labeled"] is True


def test_date_tokens_strip_sentence_punctuation():
    assert extract_hotel_dates(
        "Book a Deluxe room from 26 December to 28 December."
    ) == ["26 December", "28 December"]
    assert extract_hotel_dates("Book 28 December.") == ["28 December"]
    assert extract_hotel_date_roles(
        "Check in 26 December. Check out 28 December."
    )["check_out_date"] == "28 December"


def test_hindi_month_names_extract_and_keep_roles():
    result = extract_hotel_date_roles(
        "मुझे 26 दिसंबर से 28 दिसंबर तक कमरा चाहिए")
    assert result["check_in_date"] == "26 दिसंबर"
    assert result["check_out_date"] == "28 दिसंबर"
    assert extract_hotel_dates("26 दिसंबर से 28 दिसंबर") == [
        "26 दिसंबर", "28 दिसंबर"]
