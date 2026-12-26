"""Slot extraction helpers for hotel conversation slot filling."""

from __future__ import annotations

import re

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5,
    "panch": 5, "chhe": 6, "chhah": 6, "saat": 7, "aath": 8, "nau": 9,
    "das": 10,
}
NUMBER_TOKEN = (
    r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"ek|do|teen|char|chaar|paanch|panch|chhe|chhah|saat|aath|nau|das)"
)
GUEST_PATTERNS = (
    rf"\b(?:number\s+(?:of|off)\s+)?(?:guests?|gifts?)"
    rf"(?:\s+(?:count|number))?\s*(?:is|are|was|were|=|:|of)?\s*"
    rf"(?:only|just|exactly|about|around|approx(?:imately)?)?\s*"
    rf"({NUMBER_TOKEN})\b",
    rf"\b({NUMBER_TOKEN})\s+(?:guests?|gifts?|people|persons?|adults?|"
    r"pax|members?|log|लोग|मेहमान)\b",
    rf"\b(?:we\s+are|we're|there\s+are|party\s+of|group\s+of|"
    rf"family\s+of|for)\s+({NUMBER_TOKEN})\b"
    r"(?!\s+(?:nights?|rooms?|days?|hours?|weeks?|months?))",
)
NO_PREFERENCE_PHRASES = (
    "any", "anything", "whatever", "any room", "any type",
    "no preference", "no pref", "dont know", "i dont know",
    "do not know", "i do not know", "not sure", "im not sure",
    "i am not sure", "doesnt matter", "does not matter",
    "koi bhi", "kuch bhi", "pata nahi", "nahi pata", "pata nahin",
    "nahin pata", "maloom nahi", "nahi maloom", "koi farak nahi",
    "farak nahi", "jo bhi", "kuch bhi chalega",
)
NO_PREFERENCE_PATTERN = re.compile(
    r"\b(?:don'?t|do\s+not|dont)\s+know\b|"
    r"\bnot\s+sure\b|"
    r"\bno\s+(?:idea|clue)\b|"
    r"\b(?:i\s+am|i'm|im)\s+not\s+sure\b|"
    r"\bno\s+preference\b|"
    r"\bdoesn'?t\s+matter\b|"
    r"\bdoes\s+not\s+matter\b|"
    r"\banything\s+(?:is\s+)?(?:fine|ok|okay)\b|"
    r"\bany\s+(?:room|type)(?:\s+type)?\b|"
    r"\bany\s+(?:is\s+)?(?:fine|ok|okay)\b|"
    r"\bwhatever\s+(?:is\s+)?(?:fine|ok|okay|available)\b|"
    r"\bkoi\s+bhi\b|\bkuch\s+bhi\b|"
    r"\b(?:pata|maloom)\s+(?:nahi|nahin)\b|"
    r"\b(?:nahi|nahin)\s+(?:pata|maloom)\b|"
    r"\b(?:koi\s+)?(?:farak|farq)\s+nahi\b|"
    r"\bjo\s+bhi\b|"
    r"\baap\s+(?:decide|choose)\s+karo\b|"
    r"\bjaisa\s+aap\s+(?:kahein|kahen|bolein)\b|"
    r"पता नहीं|नहीं पता|मालूम नहीं|फर्क नहीं|कोई भी|कुछ भी",
    re.IGNORECASE,
)


def number_value(token):
    value = (token or "").strip().lower()
    if value.isdigit():
        return int(value)
    return NUMBER_WORDS.get(value)


CHILD_GUEST_PATTERN = re.compile(
    rf"\b({NUMBER_TOKEN})\s+"
    r"(?:children|child|kids?|बच्चे|बच्चों|बच्चा)\b",
    re.IGNORECASE,
)


def _extract_guest_count_only(source):
    for pattern in GUEST_PATTERNS:
        match = re.search(pattern, source, re.IGNORECASE)
        if match:
            value = number_value(match.group(1))
            if value is not None and value > 0:
                return value
    return None


def extract_guest_count(text):
    source = text or ""
    child_match = CHILD_GUEST_PATTERN.search(source)
    if child_match:
        child_count = number_value(child_match.group(1))
        if child_count and child_count > 0:
            without_children = (
                source[:child_match.start()] + " " + source[child_match.end():])
            adult_count = _extract_guest_count_only(without_children)
            return (adult_count or 0) + child_count
    return _extract_guest_count_only(source)


def is_no_preference(text):
    source = (text or "").strip()
    normalized = re.sub(r"[^a-z0-9\u0900-\u097f ]", "", source.casefold())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if normalized in NO_PREFERENCE_PHRASES:
        return True
    return bool(NO_PREFERENCE_PATTERN.search(source))


ROOM_TYPE_OPTIONS = ("Standard", "Deluxe", "Premium", "Suite", "Family")
ROOM_TYPE_ALIASES = {
    "std": "Standard",
    "standrad": "Standard",
    "standar": "Standard",
    "delux": "Deluxe",
    "delyx": "Deluxe",
    "delxe": "Deluxe",
    "premimum": "Premium",
    "premiun": "Premium",
    "suit": "Suite",
    "swite": "Suite",
    "famly": "Family",
    "famili": "Family",
    "स्टैंडर्ड": "Standard",
    "स्टैंडड": "Standard",
    "डीलक्स": "Deluxe",
    "डिलक्स": "Deluxe",
    "प्रीमियम": "Premium",
    "सुइट": "Suite",
    "फैमिली": "Family",
    "फ़ैमिली": "Family",
}
ROOM_TYPE_PATTERN = re.compile(
    r"\b(standard|deluxe|premium|suite|family|executive|single|double|twin|"
    r"std|standrad|standar|delux|delyx|delxe|premimum|premiun|suit|swite|"
    r"famly|famili)\b",
    re.IGNORECASE,
)
ROOM_AVAILABILITY_CUE_PATTERN = re.compile(
    r"\b(?:rooms?\s+(?:are\s+)?available|available\s+rooms?|"
    r"room\s+availability|availability|vacancy|any\s+rooms?|"
    r"rooms?\s+tonight)\b|कमरा उपलब्ध|कमरे उपलब्ध|खाली कमरा",
    re.IGNORECASE,
)
ROOM_QUESTION_CUE_PATTERN = re.compile(
    r"\b(?:what|which|tell|describe|list|show|explain|different|available|"
    r"options?|choices?|kaun|kaunse|kya|kitne|prakar|batao|batayein)\b|"
    r"कौन|क्या|कितने|प्रकार|बताइए|बताओ",
    re.IGNORECASE,
)
ROOM_MENTION_PATTERN = re.compile(
    r"\b(?:rooms?|room\s+types?|accommodation)\b|कमर|रूम",
    re.IGNORECASE,
)
ROOM_TYPES_PHRASE_PATTERN = re.compile(
    r"\btypes?\s+of\s+rooms?\b|\brooms?\s+(?:kinds?|options?)\b",
    re.IGNORECASE,
)
ROOM_ORDINAL_INDEX = {
    "first": 0, "1st": 0, "1": 0,
    "second": 1, "2nd": 1, "2": 1,
    "third": 2, "3rd": 2, "3": 2,
    "fourth": 3, "4th": 3, "4": 3,
    "fifth": 4, "5th": 4, "5": 4,
}


def extract_room_type(text):
    source = text or ""
    match = ROOM_TYPE_PATTERN.search(source)
    if match:
        token = match.group(1).casefold()
        return ROOM_TYPE_ALIASES.get(token, match.group(1).title())
    for token, room_type in sorted(
            ((key, value) for key, value in ROOM_TYPE_ALIASES.items()
             if re.search(r"[\u0900-\u097f]", key)),
            key=lambda item: len(item[0]), reverse=True):
        if token in source:
            return room_type
    return None


def asks_room_types(text):
    source = text or ""
    if not ROOM_MENTION_PATTERN.search(source):
        return False
    if extract_room_type(source) is not None:
        return False
    if (ROOM_AVAILABILITY_CUE_PATTERN.search(source)
            and not re.search(
                r"\broom\s+types?\b|\btypes?\s+of\s+rooms?\b",
                source, re.IGNORECASE)):
        return False
    normalized = re.sub(r"[^a-z\s]", " ", source.casefold())
    normalized = " ".join(normalized.split())
    if normalized in {
            "room type", "room types", "rooms", "room options",
            "room kinds"}:
        return True
    if ROOM_TYPES_PHRASE_PATTERN.search(source):
        return True
    room_type_mention = re.search(r"\broom\s+types?\b", source, re.I)
    has_question = "?" in source or bool(
        ROOM_QUESTION_CUE_PATTERN.search(source))
    if room_type_mention and has_question:
        return True
    if ROOM_QUESTION_CUE_PATTERN.search(source):
        if re.search(
                r"\b(?:price|prices|rate|rates|cost|costs|tariff|"
                r"charges?|amount|bill|number|floor)\b",
                source, re.I):
            return False
        return True
    return False


def is_room_type_unknown(text):
    return is_no_preference(text)


def extract_room_ordinal_choice(text):
    source = (text or "").strip()
    if re.search(r"[\u0900-\u097f]", source):
        return None
    normalized = re.sub(r"[^a-z0-9\s]", " ", source.casefold())
    normalized = " ".join(normalized.split())
    if not normalized or len(normalized.split()) > 7:
        return None
    if re.search(
            r"\b(?:guests?|people|persons?|adults?|children|kids?|"
            r"nights?|days?|rooms?|dates?)\b",
            normalized):
        return None
    match = re.search(
        r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|"
        r"[1-5])(?:\s+(?:one|option|choice|room|type))?\b",
        normalized)
    if not match:
        return None
    tokens = normalized.split()
    if len(tokens) > 2 and not re.search(
            r"\b(?:option|choice|one|room|type|take|choose|prefer|want|"
            r"like|number|no)\b",
            normalized):
        return None
    index = ROOM_ORDINAL_INDEX.get(match.group(1))
    if index is None or index >= len(ROOM_TYPE_OPTIONS):
        return None
    return ROOM_TYPE_OPTIONS[index]
