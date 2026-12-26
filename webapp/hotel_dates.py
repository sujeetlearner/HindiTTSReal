"""Date parsing helpers for hotel booking slot filling."""

from __future__ import annotations

import re

HINDI_MONTH_PATTERN = (
    r"(?:जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|"
    r"सितंबर|सितम्बर|अक्टूबर|अक्तूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर)"
)
MONTH_NAME_PATTERN = (
    r"(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?|"
    + HINDI_MONTH_PATTERN + r")"
)
ORDINAL_WORD_PATTERN = (
    r"(?:twenty[- ](?:first|second|third|fourth|fifth|sixth|seventh|"
    r"eighth|ninth)|thirty[- ]first|thirtieth|twentieth|nineteenth|"
    r"eighteenth|seventeenth|sixteenth|fifteenth|fourteenth|thirteenth|"
    r"twelfth|eleventh|tenth|ninth|eighth|seventh|sixth|fifth|fourth|"
    r"third|second|first)"
)
DAY_TOKEN_PATTERN = (
    r"(?:\d{1,2}(?:st|nd|rd|th)?|" + ORDINAL_WORD_PATTERN + r")"
)
DURATION_WORD_PATTERN = (
    r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)"
)
HOTEL_DATE_PATTERN = (
    r"\b(?:"
    r"\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?"
    r"|\d{1,2}\.\d{1,2}\.\d{2,4}"
    rf"|(?:the\s+)?{DAY_TOKEN_PATTERN}\s+(?:of\s+)?"
    r"(?:next|this|coming)\s+month"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH_NAME_PATTERN}"
    r"(?:\s*,?\s*\d{4})?"
    rf"|(?:the\s+)?{ORDINAL_WORD_PATTERN}\s+(?:of\s+)?"
    rf"{MONTH_NAME_PATTERN}(?:\s*,?\s*\d{{4}})?"
    rf"|{MONTH_NAME_PATTERN}\s+(?:the\s+)?\d{{1,2}}(?:st|nd|rd|th)?"
    r"(?:\s*,?\s*\d{4})?"
    rf"|{MONTH_NAME_PATTERN}\s+(?:the\s+)?{ORDINAL_WORD_PATTERN}"
    r"|day after tomorrow"
    rf"|{DURATION_WORD_PATTERN}\s+(?:days?|nights?|weeks?)\s+later"
    r"|today|tonight|tomorrow|this weekend|next week|next month"
    r"|(?:(?:next|this|coming)\s+)?"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r")(?!\w)"
)


def _clean_date_token(value):
    return (value or "").strip().rstrip(".,;:!?").strip()


def extract_hotel_dates(text):
    source = text or ""
    matches = list(re.finditer(HOTEL_DATE_PATTERN, source, re.IGNORECASE))
    if len(matches) >= 2:
        return [_clean_date_token(match.group(0)) for match in matches[:2]]
    month = MONTH_NAME_PATTERN
    range_patterns = (
        re.compile(
            r"\b(?:the\s+)?(\d{1,2}(?:st|nd|rd|th)?)\s*"
            r"(?:to|till|until|through|and|-)\s*"
            r"(?:the\s+)?(\d{1,2}(?:st|nd|rd|th)?)\s+"
            rf"(?:of\s+)?({month})(?:\s*,?\s*(\d{{4}}))?(?!\w)",
            re.IGNORECASE),
        re.compile(
            rf"\b({month})\s+(?:the\s+)?(\d{{1,2}}(?:st|nd|rd|th)?)\s*"
            r"(?:to|till|until|through|and|-)\s*"
            r"(?:the\s+)?(\d{1,2}(?:st|nd|rd|th)?)"
            r"(\s*,?\s*\d{4})?(?!\w)",
            re.IGNORECASE),
        re.compile(
            r"\b(?:the\s+)?(\d{1,2}(?:st|nd|rd|th)?)\s+"
            rf"(?:of\s+)?({month})(?:\s*,?\s*(\d{{4}}))?\s*"
            r"(?:to|till|until|through|-)\s*"
            r"(?:the\s+)?(\d{1,2}(?:st|nd|rd|th)?)\b",
            re.IGNORECASE),
    )
    day_month_range = range_patterns[0].search(source)
    if day_month_range:
        day1, day2, month_name, year = day_month_range.groups()
        month_name = month_name.rstrip(".")
        suffix = f" {year}" if year else ""
        return [f"{day1} {month_name}{suffix}", f"{day2} {month_name}{suffix}"]
    month_day_range = range_patterns[1].search(source)
    if month_day_range:
        month_name, day1, day2, year_part = month_day_range.groups()
        month_name = month_name.rstrip(".")
        year_part = (year_part or "").strip()
        suffix = f" {year_part.lstrip(', ')}" if year_part else ""
        return [f"{month_name} {day1}{suffix}", f"{month_name} {day2}{suffix}"]
    same_month_range = range_patterns[2].search(source)
    if same_month_range:
        day1, month_name, year, day2 = same_month_range.groups()
        month_name = month_name.rstrip(".")
        suffix = f" {year}" if year else ""
        return [f"{day1} {month_name}{suffix}", f"{day2} {month_name}{suffix}"]
    month_search = re.search(MONTH_NAME_PATTERN, source, re.IGNORECASE)
    check_in_day = re.search(
        r"\bcheck[\s-]*in\b[^\d]{0,25}(\d{1,2})(?:st|nd|rd|th)?\b",
        source, re.IGNORECASE)
    check_out_day = re.search(
        r"\bcheck[\s-]*out\b[^\d]{0,25}(\d{1,2})(?:st|nd|rd|th)\b",
        source, re.IGNORECASE)
    if month_search and check_in_day and check_out_day and len(matches) <= 1:
        month_name = month_search.group(0).rstrip(".")
        year_match = re.search(r"\b(20\d{2})\b", source)
        suffix = f" {year_match.group(1)}" if year_match else ""
        return [
            f"{check_in_day.group(1)} {month_name}{suffix}",
            f"{check_out_day.group(1)} {month_name}{suffix}",
        ]
    return [_clean_date_token(match.group(0)) for match in matches[:1]]


CHECK_IN_LABEL_RE = re.compile(
    r"\b(?:check[\s-]*in|checkin|checking(?!\s*out)|"
    r"arriv(?:e|al|ing|ed)?|reach(?:ing)?)\b",
    re.IGNORECASE)
CHECK_OUT_LABEL_RE = re.compile(
    r"\b(?:check[\s-]*out|checkout|checking[\s-]*out|"
    r"depart(?:ure|ing|ed)?|leav(?:e|ing|es)?|exit)\b",
    re.IGNORECASE)


def _date_role_from_labels(source, start, end, previous_end, next_start):
    prefix = source[max(previous_end, start - 55):start]
    suffix_end = min(len(source), next_start if next_start else end + 30)
    suffix = source[end:suffix_end]
    suffix = re.split(r"[,.;!?]|\b(?:and|aur)\b", suffix, maxsplit=1)[0]
    prefix_candidates = []
    suffix_candidates = []
    for regex, role in (
            (CHECK_IN_LABEL_RE, "check_in_date"),
            (CHECK_OUT_LABEL_RE, "check_out_date")):
        for match in regex.finditer(prefix):
            prefix_candidates.append((start - match.end(), role))
        for match in regex.finditer(suffix):
            suffix_candidates.append((match.start(), role))
    if prefix_candidates:
        prefix_candidates.sort(
            key=lambda item: (item[0], item[1] != "check_in_date"))
        return prefix_candidates[0][1]
    if suffix_candidates:
        suffix_candidates.sort(
            key=lambda item: (item[0], item[1] != "check_in_date"))
        return suffix_candidates[0][1]
    return None


def extract_hotel_date_roles(text):
    """Return resolved hotel dates plus labeled check-in/check-out roles."""
    source = text or ""
    dates = extract_hotel_dates(source)
    matches = list(re.finditer(HOTEL_DATE_PATTERN, source, re.IGNORECASE))
    roles = {}
    for index, match in enumerate(matches):
        previous_end = matches[index - 1].end() if index else 0
        next_start = matches[index + 1].start() if index + 1 < len(matches) else None
        role = _date_role_from_labels(
            source, match.start(), match.end(), previous_end, next_start)
        if role and role not in roles:
            roles[role] = _clean_date_token(match.group(0))
    if len(dates) >= 2:
        if not roles:
            roles = {
                "check_in_date": dates[0],
                "check_out_date": dates[1],
            }
        elif "check_in_date" in roles and "check_out_date" not in roles:
            roles["check_out_date"] = next(
                (item for item in dates if item != roles["check_in_date"]),
                dates[-1])
        elif "check_out_date" in roles and "check_in_date" not in roles:
            roles["check_in_date"] = next(
                (item for item in dates if item != roles["check_out_date"]),
                dates[0])
    elif len(dates) == 1 and not roles:
        roles = {}
    return {
        "dates": dates,
        "check_in_date": roles.get("check_in_date"),
        "check_out_date": roles.get("check_out_date"),
        "labeled": bool(roles),
    }
