from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from zoneinfo import ZoneInfo

from hotel_dates import ORDINAL_WORD_PATTERN
from hotel_slots import ROOM_TYPE_ALIASES, number_value

try:
    INDIA_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    INDIA_TZ = None

ALLOWED_SLOTS = (
    "check_in_date",
    "check_out_date",
    "guest_count",
    "room_type",
    "room_count",
    "room_number",
    "reservation_reference",
    "callback_time",
    "issue",
    "requested_change",
)
DATE_SLOTS = ("check_in_date", "check_out_date")
INTEGER_LIMITS = {
    "guest_count": (1, 50),
    "room_count": (1, 20),
}
ROOM_TYPE_OPTIONS = ("Standard", "Deluxe", "Premium", "Suite", "Family")
ROOM_TYPE_EXTENDED = ("Executive", "Single", "Double", "Twin")
MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
    "जनवरी": 1, "फ़रवरी": 2, "फरवरी": 2, "मार्च": 3,
    "अप्रैल": 4, "मई": 5, "जून": 6, "जुलाई": 7, "अगस्त": 8,
    "सितंबर": 9, "सितम्बर": 9, "अक्टूबर": 10, "अक्तूबर": 10,
    "नवंबर": 11, "नवम्बर": 11, "दिसंबर": 12, "दिसम्बर": 12,
}
WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
_WEEKDAY_RE = re.compile(
    r"\b(?:(next|this|coming)\s+)?("
    + "|".join(sorted(WEEKDAYS, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
MONTH_TOKEN_PATTERN = r"([a-z]{3,9}|[\u0900-\u097f]{2,14})"
_DAY_FIRST_RE = re.compile(
    r"\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
    + MONTH_TOKEN_PATTERN + r"\.?(?:\s*,?\s*(\d{4}))?\b",
    re.IGNORECASE,
)
_MONTH_FIRST_RE = re.compile(
    r"\b" + MONTH_TOKEN_PATTERN + r"\.?\s+(?:the\s+)?(\d{1,2})"
    r"(?:st|nd|rd|th)?(?:\s*,?\s*(\d{4}))?\b",
    re.IGNORECASE,
)
_ISO_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_NUMERIC_DATE_RE = re.compile(
    r"^(\d{1,2})[\/\-.](\d{1,2})(?:[\/\-.](\d{2,4}))?$")
_ROOM_NUMBER_RE = re.compile(r"^[A-Z0-9-]{1,10}$")
_REFERENCE_RE = re.compile(r"^[A-Za-z0-9-]{4,24}$")
_ORDINAL_ONES = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
    "fifteenth": 15, "sixteenth": 16, "seventeenth": 17,
    "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
    "thirtieth": 30,
}
_ORDINAL_TENS = {
    "twenty": 20,
    "thirty": 30,
}
_ORDINAL_DAY_FIRST_RE = re.compile(
    r"\b(?:the\s+)?(" + ORDINAL_WORD_PATTERN + r")\s+(?:of\s+)?"
    r"([a-z]{3,9})\.?(?:\s*,?\s*(\d{4}))?\b",
    re.IGNORECASE,
)
_ORDINAL_MONTH_FIRST_RE = re.compile(
    r"\b([a-z]{3,9})\.?\s+(?:the\s+)?(" + ORDINAL_WORD_PATTERN + r")\b",
    re.IGNORECASE,
)
_ORDINAL_RELATIVE_MONTH_RE = re.compile(
    r"^(?:the\s+)?(" + ORDINAL_WORD_PATTERN + r"|\d{1,2}(?:st|nd|rd|th)?)"
    r"\s+(?:of\s+)?(next|this|coming)\s+month$",
    re.IGNORECASE,
)
_RELATIVE_LATER_RE = re.compile(
    r"^(?:about|around|approximately|approx\.?|for)?\s*"
    r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(days?|nights?|weeks?)\s+later$",
    re.IGNORECASE,
)


def _ordinal_day(token):
    text = " ".join(
        str(token or "").strip().casefold().replace("-", " ").split())
    if not text:
        return None
    digits = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?", text)
    if digits:
        return int(digits.group(1))
    if text in _ORDINAL_ONES:
        return _ORDINAL_ONES[text]
    parts = text.split()
    if len(parts) == 2 and parts[0] in _ORDINAL_TENS:
        ones = _ORDINAL_ONES.get(parts[1])
        if ones is not None and 1 <= ones <= 9:
            return _ORDINAL_TENS[parts[0]] + ones
    return None


def today_india():
    now = datetime.now(INDIA_TZ) if INDIA_TZ is not None else datetime.now()
    return now.date()


def _reference_date(reference_date=None):
    if isinstance(reference_date, datetime):
        return reference_date.date()
    if isinstance(reference_date, date):
        return reference_date
    if isinstance(reference_date, str) and reference_date.strip():
        try:
            return date.fromisoformat(reference_date.strip()[:10])
        except ValueError:
            pass
    return today_india()


def _validate_iso(iso, reference):
    try:
        parsed = date.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return None, "invalid_date"
    if parsed < reference:
        return None, "date_in_past"
    return parsed.isoformat(), None


def _make_date(year, month, day, reference, explicit_year):
    try:
        parsed = date(int(year), int(month), int(day))
    except ValueError:
        return None, "invalid_date"
    if explicit_year:
        if parsed < reference:
            return None, "date_in_past"
        return parsed.isoformat(), None
    if parsed < reference:
        try:
            parsed = date(int(year) + 1, int(month), int(day))
        except ValueError:
            return None, "invalid_date"
    return parsed.isoformat(), None


def _parse_relative(source, reference):
    text = " ".join(
        re.sub(r"[^a-z0-9\s]", " ", source.casefold()).split())
    if not text:
        return None, None
    if re.fullmatch(r"(?:today|tonight|aaj)", text):
        return reference.isoformat(), None
    if re.fullmatch(r"(?:tomorrow|kal)", text):
        return (reference + timedelta(days=1)).isoformat(), None
    if re.fullmatch(
            r"(?:day\s+after\s+tomorrow|parso|parson|parson\s+ke\s+baad)",
            text):
        return (reference + timedelta(days=2)).isoformat(), None
    if re.fullmatch(r"this\s+weekend", text):
        delta = (5 - reference.weekday()) % 7
        if reference.weekday() >= 5:
            delta = 0
        return (reference + timedelta(days=delta)).isoformat(), None
    if re.fullmatch(r"next\s+weekend", text):
        base = reference + timedelta(days=7)
        delta = (5 - base.weekday()) % 7
        if base.weekday() >= 5:
            delta = 0
        return (base + timedelta(days=delta)).isoformat(), None
    match = re.fullmatch(r"(?:in\s+|after\s+)?(\d{1,2})\s+days?"
                         r"(?:\s+later)?", text)
    if match:
        days = int(match.group(1))
        if 0 <= days <= 365:
            return (reference + timedelta(days=days)).isoformat(), None
        return None, "invalid_date"
    match = re.fullmatch(r"(?:in\s+|after\s+)?(\d{1,2})\s+weeks?"
                         r"(?:\s+later)?", text)
    if match:
        weeks = int(match.group(1))
        if 0 <= weeks <= 52:
            return (reference + timedelta(weeks=weeks)).isoformat(), None
        return None, "invalid_date"
    if re.fullmatch(r"next\s+week", text):
        return (reference + timedelta(days=7)).isoformat(), None
    if re.fullmatch(r"next\s+month", text):
        month = reference.month + 1
        year = reference.year
        if month > 12:
            month = 1
            year += 1
        day = min(reference.day, calendar.monthrange(year, month)[1])
        return date(year, month, day).isoformat(), None
    match = _WEEKDAY_RE.search(text)
    if match and len(text.split()) <= 3:
        target = WEEKDAYS.get(match.group(2).lower())
        if target is not None:
            delta = (target - reference.weekday()) % 7
            if delta == 0:
                delta = 7
            return (reference + timedelta(days=delta)).isoformat(), None
    return None, None


def parse_date_to_iso(value, reference_date=None):
    reference = _reference_date(reference_date)
    if isinstance(value, datetime):
        return _validate_iso(value.date().isoformat(), reference)
    if isinstance(value, date):
        return _validate_iso(value.isoformat(), reference)
    if value is None:
        return None, "missing_date"
    source = str(value).strip()
    if not source:
        return None, "missing_date"

    match = _ISO_RE.fullmatch(source)
    if match:
        year, month, day = (int(part) for part in match.groups())
        if 1900 <= year <= 2100:
            return _validate_iso(
                date(year, month, day).isoformat()
                if _is_valid_date(year, month, day) else source,
                reference)
        return None, "invalid_date"

    match = _NUMERIC_DATE_RE.fullmatch(source)
    if match:
        first, second, year_part = match.groups()
        a, b = int(first), int(second)
        if a > 31 or b > 31 or a < 1 or b < 1:
            return None, "invalid_date"
        if a > 12 and b <= 12:
            day, month = a, b
        elif b > 12 and a <= 12:
            month, day = a, b
        else:
            day, month = a, b
        explicit_year = year_part is not None
        if year_part is None:
            year = reference.year
        else:
            year = int(year_part)
            if len(year_part) == 2:
                year += 2000
        if not 1900 <= year <= 2100:
            return None, "invalid_date"
        return _make_date(year, month, day, reference, explicit_year)

    ordinal_relative = _ORDINAL_RELATIVE_MONTH_RE.fullmatch(
        source.strip().rstrip("."))
    if ordinal_relative:
        day = _ordinal_day(ordinal_relative.group(1))
        direction = ordinal_relative.group(2).casefold()
        if day is not None:
            year = reference.year
            month = reference.month
            if direction in {"next", "coming"}:
                month += 1
                if month > 12:
                    month = 1
                    year += 1
            try:
                parsed = date(year, month, day)
            except ValueError:
                return None, "invalid_date"
            if parsed < reference:
                return None, "date_in_past"
            return parsed.isoformat(), None

    relative_iso, relative_error = _parse_relative(source, reference)
    if relative_iso or relative_error:
        return relative_iso, relative_error

    cleaned = source.replace(",", " ")
    match = _ORDINAL_DAY_FIRST_RE.search(cleaned)
    if match:
        day = _ordinal_day(match.group(1))
        month = MONTHS.get(match.group(2).lower())
        if day is not None and month is not None:
            year_part = match.group(3)
            explicit_year = year_part is not None
            year = int(year_part) if year_part else reference.year
            return _make_date(year, month, day, reference, explicit_year)
    match = _ORDINAL_MONTH_FIRST_RE.search(cleaned)
    if match:
        month = MONTHS.get(match.group(1).lower())
        day = _ordinal_day(match.group(2))
        if day is not None and month is not None:
            return _make_date(reference.year, month, day, reference, False)
    match = _DAY_FIRST_RE.search(cleaned)
    if match:
        day = int(match.group(1))
        month = MONTHS.get(match.group(2).lower())
        if month is not None:
            year_part = match.group(3)
            explicit_year = year_part is not None
            year = int(year_part) if year_part else reference.year
            return _make_date(year, month, day, reference, explicit_year)
    match = _MONTH_FIRST_RE.search(cleaned)
    if match:
        month = MONTHS.get(match.group(1).lower())
        day = int(match.group(2))
        if month is not None:
            year_part = match.group(3)
            explicit_year = year_part is not None
            year = int(year_part) if year_part else reference.year
            return _make_date(year, month, day, reference, explicit_year)
    return None, "unparsed_date"


def _is_valid_date(year, month, day):
    try:
        date(year, month, day)
        return True
    except ValueError:
        return False


def format_iso_display(iso):
    try:
        parsed = date.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return str(iso)
    return f"{parsed.day} {parsed.strftime('%b')} {parsed.year}"


STAY_NIGHTS_RE = re.compile(
    r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"ek|do|teen|char|chaar|paanch|panch|chhe|chhah|saat|aath|nau|das)"
    r"\s+(?:nights?|raat(?:ein)?|रात(?:ें)?)\b(?!\s+later)",
    re.IGNORECASE,
)


def extract_stay_nights(text):
    match = STAY_NIGHTS_RE.search(text or "")
    if not match:
        return None
    count = number_value(match.group(1))
    if count is None or count < 1 or count > 60:
        return None
    return count


def add_nights_to_iso(iso, nights):
    if not iso or not nights:
        return None
    try:
        base = date.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return None
    return (base + timedelta(days=int(nights))).isoformat()


def format_day_month_iso(iso):
    try:
        parsed = date.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return str(iso)
    return f"{parsed.day} {parsed.strftime('%B')}"


def relative_later_offset(value):
    if not isinstance(value, str):
        return None
    text = " ".join(value.strip().casefold().split())
    match = _RELATIVE_LATER_RE.fullmatch(text)
    if not match:
        return None
    count = number_value(match.group(1))
    if count is None or count < 1 or count > 365:
        return None
    if match.group(2).startswith("week"):
        count *= 7
    return count


def resolve_relative_later_date(value, check_in_iso):
    offset = relative_later_offset(value)
    if offset is None or not check_in_iso:
        return None
    try:
        base = date.fromisoformat(str(check_in_iso))
    except (TypeError, ValueError):
        return None
    return (base + timedelta(days=offset)).isoformat()


def normalize_room_type(value):
    if value is None:
        return None, "missing_room_type"
    candidate = str(value).strip().strip(".,;:!?")
    if not candidate:
        return None, "missing_room_type"
    key = " ".join(candidate.casefold().split())
    key = re.sub(r"^(?:a|an|the)\s+", "", key)
    key = re.sub(r"\s+(?:room|rooms|type|कमरा)$", "", key)
    key = key.strip()
    if not key:
        return None, "invalid_room_type"
    if key in ROOM_TYPE_ALIASES:
        return ROOM_TYPE_ALIASES[key], None
    for option in ROOM_TYPE_OPTIONS + ROOM_TYPE_EXTENDED:
        if key == option.casefold():
            return option, None
    best = None
    best_score = 0.0
    for option in ROOM_TYPE_OPTIONS:
        score = SequenceMatcher(None, key, option.casefold()).ratio()
        if score > best_score:
            best_score = score
            best = option
    if best is not None and best_score >= 0.74:
        return best, None
    return None, "invalid_room_type"


def _normalize_integer(value, low, high):
    if isinstance(value, bool):
        return None, "invalid_number"
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and value.is_integer():
        number = int(value)
    else:
        token = str(value).strip().casefold()
        if not token:
            return None, "invalid_number"
        number = number_value(token)
        if number is None:
            try:
                number = int(token)
            except ValueError:
                return None, "invalid_number"
    if number < low or number > high:
        return None, "out_of_range"
    return number, None


def _normalize_string(slot, value):
    text = " ".join(str(value).strip().split())
    if not text:
        return None, "empty_value"
    if slot == "room_number":
        candidate = re.sub(
            r"^(?:room\s*(?:number|no\.?|#)?)\s*", "", text,
            flags=re.IGNORECASE).lstrip("#").strip().upper()
        if not _ROOM_NUMBER_RE.fullmatch(candidate):
            return None, "invalid_room_number"
        return candidate, None
    if slot == "reservation_reference":
        candidate = text.upper().replace(" ", "")
        if not _REFERENCE_RE.fullmatch(candidate):
            return None, "invalid_reference"
        return candidate, None
    if slot == "callback_time":
        if len(text) > 40:
            return None, "value_too_long"
        return text, None
    if slot in ("issue", "requested_change"):
        candidate = text.strip(" .,;:!?-")
        if not candidate:
            return None, "empty_value"
        return candidate[:240], None
    return text, None


def normalize_slot_value(slot, value, reference_date=None,
                         provided_date_iso=None):
    reference = _reference_date(reference_date)
    if value is None:
        if slot in DATE_SLOTS and provided_date_iso:
            return _validate_iso(provided_date_iso, reference)
        return None, None
    if slot in DATE_SLOTS:
        if isinstance(value, str) and value.strip():
            iso, error = parse_date_to_iso(value, reference)
            if iso:
                return iso, None
            if provided_date_iso:
                iso, provided_error = _validate_iso(
                    provided_date_iso, reference)
                return iso, provided_error
            return None, error
        if provided_date_iso:
            return _validate_iso(provided_date_iso, reference)
        return None, "missing_date"
    if slot in INTEGER_LIMITS:
        low, high = INTEGER_LIMITS[slot]
        return _normalize_integer(value, low, high)
    if slot == "room_type":
        return normalize_room_type(value)
    if slot in (
            "room_number", "reservation_reference", "callback_time",
            "issue", "requested_change"):
        return _normalize_string(slot, value)
    return None, "unsupported_slot"


def normalize_slots(slots, reference_date=None, provided_dates=None,
                    base_check_in_iso=None):
    reference = _reference_date(reference_date)
    normalized = {}
    errors = []
    rejected = set()
    provided_dates = provided_dates or {}
    items = list((slots or {}).items())
    items.sort(key=lambda item: (
        0 if item[0] == "check_in_date"
        else 1 if item[0] == "check_out_date" else 2))
    for slot, value in items:
        if value is None or value == "":
            continue
        if slot not in ALLOWED_SLOTS:
            errors.append({
                "slot": slot,
                "code": "unsupported_slot",
            })
            rejected.add(slot)
            continue
        if slot == "check_out_date":
            check_in_iso = (
                normalized.get("check_in_date") or base_check_in_iso)
            relative_iso = resolve_relative_later_date(value, check_in_iso)
            if relative_iso is not None:
                normalized_value, error = _validate_iso(
                    relative_iso, reference)
            else:
                normalized_value, error = normalize_slot_value(
                    slot, value, reference_date=reference,
                    provided_date_iso=provided_dates.get(slot))
        else:
            normalized_value, error = normalize_slot_value(
                slot, value, reference_date=reference,
                provided_date_iso=provided_dates.get(slot))
        if error:
            errors.append({"slot": slot, "code": error})
            rejected.add(slot)
        elif normalized_value is not None:
            normalized[slot] = normalized_value
    date_check = validate_date_pair(normalized, reference_date=reference)
    if date_check["errors"]:
        errors.extend(date_check["errors"])
        for slot in date_check["remove_slots"]:
            normalized.pop(slot, None)
            rejected.add(slot)
    return {
        "normalized_slots": normalized,
        "errors": errors,
        "rejected_slots": sorted(rejected),
        "reference_date": reference.isoformat(),
    }


def validate_date_pair(normalized_slots, reference_date=None):
    errors = []
    remove_slots = []
    check_in = (normalized_slots or {}).get("check_in_date")
    check_out = (normalized_slots or {}).get("check_out_date")
    if check_in and check_out:
        try:
            in_date = date.fromisoformat(check_in)
            out_date = date.fromisoformat(check_out)
        except (TypeError, ValueError):
            errors.append({
                "slot": "check_out_date",
                "code": "invalid_date",
            })
            remove_slots.extend(DATE_SLOTS)
            return {"errors": errors, "remove_slots": remove_slots}
        if out_date <= in_date:
            errors.append({
                "slot": "check_out_date",
                "code": "check_out_not_after_check_in",
            })
            remove_slots.extend(DATE_SLOTS)
    return {"errors": errors, "remove_slots": remove_slots}
