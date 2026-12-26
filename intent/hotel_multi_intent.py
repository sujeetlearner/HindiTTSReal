"""Multi-intent decomposition, validation, and action planning for hotels.

The module is deliberately independent of the TTS application. Rules can be
dictionaries or objects exposing ``get``/attributes (for example, the
``ResponseRule`` objects in ``webapp/app.py``).
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
EMERGENCY_INTENT = "emergency"
ISSUE_INTENTS = frozenset({
    "housekeeping_or_maintenance", "housekeeping_request",
    "maintenance_request", "complaint", "billing_or_refund",
    "lost_and_found",
})
CONFIRMATION_INTENTS = frozenset({
    "new_booking", "cancel_reservation", "modify_reservation",
    "decline_booking", "billing_or_refund", "group_or_event_booking",
    "emergency",
})
NEGATION_CUES = frozenset({
    "not", "no", "never", "without", "dont", "doesnt", "didnt", "isnt",
    "wont", "cant", "cannot", "nahi", "nahin", "mat", "na", "नहीं", "मत",
    "ना",
})
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
MONTH_PATTERN = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\.?"
)
DATE_PATTERN = (
    r"\b(?:"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"\d{1,2}\.\d{1,2}\.\d{2,4}|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH_PATTERN}"
    r"(?:\s*,?\s*\d{4})?|"
    rf"{MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{4}})?|"
    r"day after tomorrow|"
    r"today|tonight|tomorrow|this weekend|next week|next month|"
    r"(?:(?:next|this|coming)\s+)?"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r")(?!\w)"
)
TIME_PATTERN = (
    r"\b(?:at\s+)?(\d{1,2}(?::\d{2})?\s?(?:am|pm)|noon|midnight|"
    r"morning|afternoon|evening)\b"
)
MULTI_MARKER_PATTERN = re.compile(
    r"[,;.!?]|\b(?:and|also|plus|as well as|as well|along with|then|"
    r"after that|aur|saath mein|ke saath|और|तथा|साथ में|फिर)\b",
    re.IGNORECASE,
)
CLAUSE_SPLIT_PATTERN = re.compile(
    r"\s*(?:[,;.!?]|\b(?:and|also|plus|as well as|as well|along with|"
    r"then|after that|aur|saath mein|ke saath|और|तथा|साथ में|फिर)\b)\s*",
    re.IGNORECASE,
)
LEADING_MARKER_PATTERN = re.compile(
    r"^(?:and|also|plus|then|after that|aur|and then|और|फिर)\b[\s,]*",
    re.IGNORECASE,
)
SLOT_LABELS = {
    "en": {
        "check_in_date": "check-in date",
        "check_out_date": "check-out date",
        "guest_count": "number of guests",
        "room_type": "preferred room type",
        "reservation_reference": "reservation confirmation reference",
        "requested_change": "the change you would like",
        "room_number": "room number",
        "issue": "a brief description of the issue",
        "room_count": "number of rooms",
        "callback_time": "a convenient callback time",
        "origin": "pickup location",
        "ride_datetime": "pickup date and time",
        "passenger_count": "number of passengers",
    },
    "hi": {
        "check_in_date": "चेक-इन की तारीख",
        "check_out_date": "चेक-आउट की तारीख",
        "guest_count": "मेहमानों की संख्या",
        "room_type": "पसंदीदा कमरे का प्रकार",
        "reservation_reference": "बुकिंग पुष्टि संदर्भ",
        "requested_change": "आप कौन-सा बदलाव चाहते हैं",
        "room_number": "कमरा नंबर",
        "issue": "समस्या का संक्षिप्त विवरण",
        "room_count": "कमरों की संख्या",
        "callback_time": "वापस कॉल करने का सुविधाजनक समय",
        "origin": "पिकअप स्थान",
        "ride_datetime": "पिकअप की तारीख और समय",
        "passenger_count": "यात्रियों की संख्या",
    },
    "hinglish": {
        "check_in_date": "check-in date",
        "check_out_date": "check-out date",
        "guest_count": "guests ki sankhya",
        "room_type": "pasandida room type",
        "reservation_reference": "booking confirmation reference",
        "requested_change": "aapko kaunsa change chahiye",
        "room_number": "room number",
        "issue": "issue ki chhoti si detail",
        "room_count": "rooms ki sankhya",
        "callback_time": "callback ka convenient time",
        "origin": "pickup location",
        "ride_datetime": "pickup date aur time",
        "passenger_count": "passengers ki sankhya",
    },
}
INTRO_TEXT = {
    "en": "I can help with both requests.",
    "hi": "मैं दोनों अनुरोधों में मदद कर सकता हूँ।",
    "hinglish": "Main dono requests mein help kar sakta hoon.",
}
INTRO_TEXT_MANY = {
    "en": "I can help with these requests.",
    "hi": "मैं इन अनुरोधों में मदद कर सकता हूँ।",
    "hinglish": "Main in requests mein help kar sakta hoon.",
}
CONFIRM_ACK_TEXT = {
    "en": "Thank you. I have noted your confirmation and will proceed with these requests.",
    "hi": "धन्यवाद। मैंने आपकी पुष्टि नोट कर ली है और इन अनुरोधों को आगे बढ़ाऊँगा।",
    "hinglish": "Thank you. Maine aapki confirmation note kar li hai aur in requests ko aage badhaunga.",
}
MISSING_TEXT = {
    "en": "Please share: {slots}.",
    "hi": "कृपया यह जानकारी बताइए: {slots}।",
    "hinglish": "Please yeh details batayein: {slots}.",
}
CONFIRM_TEXT = {
    "en": "Please confirm before I proceed with this request.",
    "hi": "कृपया इस अनुरोध को आगे बढ़ाने से पहले पुष्टि कीजिए।",
    "hinglish": "Please is request ko aage badhane se pehle confirm kijiye.",
}
CLARIFY_TEXT = {
    "en": "I could not safely verify one of the requests, so please clarify it before I proceed.",
    "hi": "मैं एक अनुरोध को सुरक्षित रूप से सत्यापित नहीं कर सका, कृपया आगे बढ़ने से पहले उसे स्पष्ट कीजिए।",
    "hinglish": "Main ek request verify nahi kar paya, please aage badhne se pehle use clear kijiye.",
}
DEFER_TEXT = {
    "en": "Once you are safe, I can help with your other request.",
    "hi": "आप सुरक्षित होने के बाद मैं आपके अन्य अनुरोध में मदद कर सकता हूँ।",
    "hinglish": "Aap safe hone ke baad main aapki doosri request mein help kar sakta hoon.",
}
NEGATION_ACK_TEXT = {
    "en": "Understood. I will not proceed with that request.",
    "hi": "समझ गया। मैं वह अनुरोध आगे नहीं बढ़ाऊँगा।",
    "hinglish": "Samajh gaya. Main woh request aage nahi badhaunga.",
}
NO_TASK_TEXT = {
    "en": "I’m sorry, I didn’t understand your request. Could you please tell me what you need?",
    "hi": "क्षमा कीजिए, मैं समझ नहीं पाया। कृपया बताइए आपको क्या चाहिए।",
    "hinglish": "Sorry, main samajh nahi paya. Please batayein aapko kya chahiye.",
}
ACK_TEXT = {
    "en": "Got it. I have noted those details and will pass them to the team.",
    "hi": "समझ गया। मैंने ये जानकारी नोट कर ली है और टीम तक पहुँचा दूँगा।",
    "hinglish": "Samajh gaya. Maine yeh details note kar li hain aur team tak pahuncha dunga.",
}


def normalize(text):
    cleaned = (text or "").casefold().replace("'", "").replace("’", "")
    value = re.sub(r"[^\w\s\u0900-\u097f]", " ", cleaned)
    return " ".join(value.split())


def has_multi_intent_markers(query):
    return bool(MULTI_MARKER_PATTERN.search(query or ""))


def is_confirmation_reply(query):
    normalized = normalize(query)
    if not normalized:
        return False
    return normalized in {
        "yes", "yeah", "yep", "yup", "ok", "okay", "sure", "confirm",
        "confirmed", "i confirm", "please proceed", "proceed", "go ahead",
        "yes please", "yes please proceed", "yes proceed", "yes go ahead",
        "okay please proceed", "ok please proceed", "haan", "haan please",
        "ji haan", "ji ha", "theek hai", "thik hai", "हाँ", "हां",
        "ठीक है", "हाँ जी",
    }


def split_clauses(query):
    parts = CLAUSE_SPLIT_PATTERN.split(query or "")
    clauses = []
    for part in parts:
        clause = LEADING_MARKER_PATTERN.sub("", (part or "").strip())
        clause = clause.strip(" ,;.!?")
        if clause:
            clauses.append(clause)
    return clauses


def _rule_field(rule, key, default=None):
    if isinstance(rule, dict):
        return rule.get(key, default)
    getter = getattr(rule, "get", None)
    if callable(getter):
        try:
            value = getter(key, default)
        except TypeError:
            value = getter(key)
        if value is not None:
            return value
    return getattr(rule, key, default)


def _int_value(value):
    if isinstance(value, int):
        return value
    token = str(value).strip().lower()
    if token.isdigit():
        return int(token)
    return NUMBER_WORDS.get(token)


def extract_slots(text, intent=None, known_slots=None):
    known = dict(known_slots or {})
    slots = {}
    room_type = re.search(
        r"\b(standard|deluxe|premium|suite|family|single|double|twin)\b",
        text or "", re.IGNORECASE)
    if room_type:
        slots["room_type"] = room_type.group(1).title()
    adult_match = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:adults?|guests?|people|persons?|pax)\b",
        text or "", re.IGNORECASE)
    child_match = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:children|child|kids?)\b",
        text or "", re.IGNORECASE)
    guest_count = 0
    found_guests = False
    for match in (adult_match, child_match):
        if match:
            value = _int_value(match.group(1))
            if value:
                guest_count += value
                found_guests = True
    if not found_guests:
        room_for_match = re.search(
            r"\broom for\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
            text or "", re.IGNORECASE)
        if room_for_match:
            value = _int_value(room_for_match.group(1))
            if value:
                guest_count = value
                found_guests = True
    if found_guests:
        slots["guest_count"] = guest_count
    room_count = re.search(
        r"\b(\d+)\s+rooms?\b", text or "", re.IGNORECASE)
    if room_count:
        slots["room_count"] = int(room_count.group(1))
    room_number = re.search(
        r"\broom\s+(?:number|no\.?|#)\s*([A-Z0-9-]+)\b|"
        r"\broom\s+#?(\d{1,5}[A-Z]?)\b",
        text or "", re.IGNORECASE)
    if room_number:
        slots["room_number"] = next(
            group for group in room_number.groups() if group)
    dates = re.findall(DATE_PATTERN, text or "", re.IGNORECASE)
    if len(dates) >= 2:
        slots["check_in_date"] = dates[0]
        slots["check_out_date"] = dates[1]
    elif len(dates) == 1:
        if not known.get("check_in_date"):
            slots["check_in_date"] = dates[0]
        elif not known.get("check_out_date"):
            slots["check_out_date"] = dates[0]
        else:
            slots["check_in_date"] = dates[0]
    time_match = re.search(TIME_PATTERN, text or "", re.IGNORECASE)
    if time_match:
        slots["callback_time"] = time_match.group(1).strip()
    reference = re.search(
        r"\b(?:confirmation|reservation|booking)\s*"
        r"(?:(?:number|no|code|reference|ref)\s*)?(?:is|:|#)?\s*"
        r"(?!(?:status|details?|information|info|confirmation|summary|"
        r"change|modify|cancel)\b)([A-Z0-9-]{5,})\b",
        text or "", re.IGNORECASE)
    if reference:
        slots["reservation_reference"] = reference.group(1)
    if intent in ISSUE_INTENTS:
        slots["issue"] = (text or "").strip()
    if intent == "modify_reservation":
        slots["requested_change"] = (text or "").strip()
    if intent == "airport_transfer":
        if time_match:
            slots["ride_datetime"] = time_match.group(1).strip()
        if dates:
            slots["ride_datetime"] = " ".join(dates[:2] + (
                [time_match.group(1)] if time_match else []))
        lowered = normalize(text)
        if "airport" in lowered:
            slots["origin"] = "airport"
        elif "railway" in lowered or "station" in lowered:
            slots["origin"] = "railway station"
        if "guest_count" in slots:
            slots["passenger_count"] = slots["guest_count"]
    return slots


NEGATION_REQUEST_ACTIONS = frozenset({
    "cancel", "book", "reserve", "change", "modify", "update", "clean",
    "send", "bring", "call", "wake", "wakeup", "wake-up", "schedule",
    "arrange", "order", "need", "want", "require", "do", "make", "prepare",
    "repair", "fix", "check", "disturb", "deliver", "provide", "give",
    "housekeeping", "cleaning", "laundry", "taxi", "cab", "service",
    "pickup", "pick", "alarm", "reservation", "booking", "interested",
    "chahiye", "chahie", "chahiye.", "karo", "karna", "kijiye", "bhejo",
    "bhejiye", "badlo", "badal", "badalna", "badalne", "करो", "करना",
    "कीजिए", "भेजो", "भेजिए", "चाहिए", "बदलो", "बदलना", "बदलने", "सफाई",
    "साफ",
})


def _looks_negated(clause, intent, match_type, trigger=None):
    if intent == "decline_booking":
        return False
    if match_type == "phrase_negated":
        return True
    tokens = normalize(clause).split()
    if not tokens:
        return False
    if "please" in tokens:
        return False
    for index, token in enumerate(tokens[:5]):
        if token not in NEGATION_CUES or token == "without":
            continue
        next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
        prev_token = tokens[index - 1] if index > 0 else ""
        if token == "no":
            nearby = tokens[index + 1:index + 3]
            if any(item in NEGATION_REQUEST_ACTIONS for item in nearby):
                return True
            continue
        if (token == "not"
                and prev_token in {"is", "are", "was", "were", "be",
                                   "feels", "looks", "seems", "still"}
                and next_token in {"clean", "working", "available",
                                   "fixed", "repaired", "ready"}):
            continue
        if next_token in NEGATION_REQUEST_ACTIONS:
            return True
    return False


class DeterministicMultiIntentExtractor:
    def __init__(self, match_clause):
        self.match_clause = match_clause

    def extract(self, query):
        clauses = split_clauses(query)
        tasks = []
        pending_prefix = []
        for clause in clauses:
            match = self.match_clause(clause)
            if match is None:
                if tasks:
                    tasks[-1]["evidence"] = (
                        tasks[-1]["evidence"] + " " + clause).strip()
                else:
                    pending_prefix.append(clause)
                continue
            rule = match.get("rule")
            intent = match.get("intent") or _rule_field(rule, "intent")
            evidence = " ".join(pending_prefix + [clause]).strip()
            pending_prefix = []
            match_type = match.get("match_type", "phrase")
            trigger = match.get("matched_trigger") or match.get("trigger")
            polarity = (
                "negative"
                if _looks_negated(clause, intent, match_type, trigger)
                else "positive"
            )
            if (tasks and tasks[-1]["intent"] == intent
                    and tasks[-1]["polarity"] == polarity):
                tasks[-1]["evidence"] = (
                    tasks[-1]["evidence"] + " " + clause).strip()
                continue
            tasks.append({
                "local_id": f"T{len(tasks) + 1}",
                "evidence": evidence,
                "intent": intent,
                "polarity": polarity,
                "slots": {},
                "depends_on": [],
                "match_type": match_type,
                "score": match.get("score"),
                "source": "rules",
            })
        return {"status": "ok", "tasks": tasks, "source": "rules"}


def _load_json_payload(raw):
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])


class OllamaMultiIntentExtractor:
    def __init__(self, rules, model=None, url=None, timeout=None):
        self.allowed_intents = [
            _rule_field(rule, "intent") for rule in rules
            if _rule_field(rule, "intent")
        ]
        self.model = model or os.environ.get(
            "MULTI_INTENT_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.url = (
            url or os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL)
        ).rstrip("/")
        self.timeout = float(
            timeout or os.environ.get("MULTI_INTENT_OLLAMA_TIMEOUT", "15"))

    def _prompt(self, query, conversation_state=None):
        state = conversation_state or {}
        active_tasks = state.get("tasks") or []
        return (
            "You decompose a hotel receptionist utterance into independent "
            "tasks. Return JSON only, with this shape:\n"
            '{"status":"ok","tasks":[{"local_id":"T1",'
            '"evidence":"exact substring of the utterance",'
            '"intent":"allowed intent","polarity":"positive|negative|uncertain",'
            '"slots":{},"depends_on":[]}]}\n'
            "Rules:\n"
            "- Create one task per independent customer outcome and backend "
            "workflow.\n"
            "- Do not split a single request because it has several details.\n"
            "- Evidence must be an exact substring of the utterance.\n"
            "- Mark a negated request as polarity negative.\n"
            "- Use only allowed intents; never invent an intent.\n"
            "- Extract only information explicitly present in the utterance.\n"
            "- Use depends_on for conditional or sequential tasks.\n"
            f"Allowed intents: {', '.join(self.allowed_intents)}\n"
            f"Active task state: {json.dumps(active_tasks, ensure_ascii=False)}\n"
            f"Utterance: {query}\n"
        )

    def extract(self, query, conversation_state=None):
        payload = {
            "model": self.model,
            "prompt": self._prompt(query, conversation_state),
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        request = urllib.request.Request(
            f"{self.url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(
                    request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            data = _load_json_payload(body.get("response", ""))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError,
                json.JSONDecodeError) as exc:
            return {"status": "error", "tasks": [], "error": str(exc)}
        tasks = data.get("tasks") if isinstance(data, dict) else None
        if not isinstance(tasks, list):
            return {"status": "error", "tasks": [], "error": "invalid tasks"}
        cleaned = []
        for index, task in enumerate(tasks, 1):
            if not isinstance(task, dict):
                continue
            cleaned.append({
                "local_id": str(task.get("local_id") or f"T{index}"),
                "evidence": str(task.get("evidence") or "").strip(),
                "intent": str(task.get("intent") or "").strip(),
                "polarity": str(
                    task.get("polarity") or "positive").strip().lower(),
                "slots": task.get("slots") if isinstance(
                    task.get("slots"), dict) else {},
                "depends_on": task.get("depends_on") if isinstance(
                    task.get("depends_on"), list) else [],
                "source": "ollama",
            })
        return {"status": "ok", "tasks": cleaned, "source": "ollama"}


class MultiIntentPlanner:
    def __init__(self, rules, intent_classifier=None, slot_extractor=None):
        self.rules = tuple(rules)
        self.rules_by_intent = {
            _rule_field(rule, "intent"): rule for rule in self.rules
            if _rule_field(rule, "intent")
        }
        self.intent_classifier = intent_classifier
        self.slot_extractor = slot_extractor or extract_slots

    def _verify_intent(self, task):
        if self.intent_classifier is None:
            return None
        if task.get("source") != "ollama":
            return None
        try:
            prediction = self.intent_classifier.predict(task["evidence"])
        except Exception:
            return "classifier_error"
        if not prediction:
            return None
        if prediction.get("status") == "out_of_scope":
            return "classifier_out_of_scope"
        alternatives = prediction.get("alternatives") or []
        top_intent = alternatives[0]["intent"] if alternatives else None
        if (prediction.get("status") == "matched"
                and prediction.get("intent") != task["intent"]):
            return "classifier_disagrees"
        if prediction.get("status") == "uncertain" and top_intent != task["intent"]:
            return "classifier_uncertain"
        return None

    def _build_task(self, raw, index, query, previous_tasks,
                    extraction_source="rules"):
        rule = self.rules_by_intent.get(raw.get("intent"))
        task_id = str(raw.get("local_id") or f"T{index}")
        evidence = (raw.get("evidence") or "").strip()
        intent = (raw.get("intent") or "").strip()
        polarity = (raw.get("polarity") or "positive").strip().lower()
        errors = []
        if rule is None:
            errors.append("unknown_intent")
        if not evidence:
            errors.append("missing_evidence")
        elif normalize(evidence) not in normalize(query):
            errors.append("evidence_not_in_query")
        if polarity not in {"positive", "negative", "uncertain"}:
            polarity = "uncertain"
        prior = previous_tasks.get(task_id)
        if prior is None:
            prior = next(
                (task for task in previous_tasks.values()
                 if task.get("intent") == intent
                 and task.get("status") != "completed"),
                None,
            )
        slots = dict((prior or {}).get("slots") or {})
        raw_slots = raw.get("slots") if isinstance(raw.get("slots"), dict) else {}
        slots.update(raw_slots)
        extracted = self.slot_extractor(
            evidence, intent=intent, known_slots=slots)
        for key, value in extracted.items():
            if value is not None:
                slots.setdefault(key, value)
        required_slots = tuple(_rule_field(rule, "required_slots", ()) or ())
        task = {
            "task_id": task_id,
            "local_id": task_id,
            "intent": intent,
            "evidence": evidence,
            "polarity": polarity,
            "slots": slots,
            "missing_slots": [],
            "status": "pending",
            "errors": errors,
            "depends_on": [str(item) for item in raw.get("depends_on") or []],
            "next_action": _rule_field(rule, "next_action"),
            "requires_backend": bool(
                _rule_field(rule, "requires_backend", False)),
            "requires_human": bool(
                _rule_field(rule, "requires_human", False)),
            "confirmation_required": bool(
                intent in CONFIRMATION_INTENTS
                or _rule_field(rule, "requires_backend", False)),
            "source": raw.get("source") or extraction_source or "rules",
            "required_slots": list(required_slots),
        }
        if polarity != "positive":
            task["status"] = "skipped"
            return task
        if errors:
            task["status"] = "needs_clarification"
            return task
        verification_error = self._verify_intent(task)
        if verification_error:
            task["errors"].append(verification_error)
            task["status"] = "needs_clarification"
            return task
        task["missing_slots"] = [
            slot for slot in required_slots if not slots.get(slot)
        ]
        task["status"] = (
            "needs_slots" if task["missing_slots"] else "ready_for_backend")
        return task

    def _finalize_plan(self, tasks, extraction, query, language,
                       hotel_name, turn_number):
        active = [
            task for task in tasks
            if task["status"] not in {"skipped", "rejected"}
        ]
        emergency_tasks = [
            task for task in active
            if task["intent"] == EMERGENCY_INTENT
            and task["status"] != "deferred"
        ]
        if emergency_tasks:
            for task in active:
                if task["intent"] != EMERGENCY_INTENT:
                    task["status"] = "deferred"
            overall_status = "emergency"
        else:
            statuses = {task["status"] for task in active}
            if "needs_clarification" in statuses:
                overall_status = "needs_clarification"
            elif "needs_slots" in statuses:
                overall_status = "needs_slots"
            elif "waiting_dependency" in statuses:
                overall_status = "waiting_dependency"
            elif "ready_for_backend" in statuses:
                overall_status = "ready_for_backend"
            elif active:
                overall_status = "deferred"
            else:
                overall_status = "no_action"
        missing_flat = []
        for task in active:
            for slot in task.get("missing_slots", []):
                if slot not in missing_flat:
                    missing_flat.append(slot)
        if overall_status == "emergency":
            primary = emergency_tasks[0]
        else:
            primary = next(
                (task for task in active
                 if task["status"] in {"needs_slots", "needs_clarification"}),
                active[0] if active else None,
            )
        plan = {
            "status": overall_status,
            "source": extraction.get("source", "rules"),
            "tasks": tasks,
            "task_count": len(tasks),
            "active_task_count": len(active),
            "primary_task_id": primary["task_id"] if primary else None,
            "missing_slots": missing_flat,
            "confirmation_required": any(
                task.get("confirmation_required") for task in active),
            "requires_backend": any(
                task.get("requires_backend") for task in active),
            "requires_human": any(
                task.get("requires_human") for task in active),
            "next_action": primary.get("next_action") if primary else None,
            "should_use": bool(
                len(tasks) > 1
                or any(task["polarity"] != "positive" for task in tasks)
                or extraction.get("forced")
            ),
        }
        plan["response_text"] = self.format_response(
            plan, language=language, hotel_name=hotel_name,
            turn_number=turn_number)
        return plan

    def _propagate_related_slots(self, tasks):
        shared_guest_count = next(
            (task["slots"].get("guest_count") for task in tasks
             if task["slots"].get("guest_count")),
            None,
        )
        for task in tasks:
            if task["status"] not in {"needs_slots", "ready_for_backend"}:
                continue
            if (task["intent"] == "airport_transfer"
                    and shared_guest_count
                    and not task["slots"].get("passenger_count")):
                task["slots"]["passenger_count"] = shared_guest_count
                required = task.get("required_slots") or []
                task["missing_slots"] = [
                    slot for slot in required if not task["slots"].get(slot)
                ]
                task["status"] = (
                    "needs_slots" if task["missing_slots"]
                    else "ready_for_backend")

    def _apply_dependencies(self, tasks):
        by_id = {task["task_id"]: task for task in tasks}
        for task in tasks:
            if not task.get("depends_on"):
                continue
            dependencies = [
                by_id.get(dependency) for dependency in task["depends_on"]
            ]
            if any(
                    dependency is None
                    or dependency.get("status") not in {
                        "ready_for_backend", "completed"}
                    for dependency in dependencies):
                if task["status"] not in {"skipped", "needs_clarification"}:
                    task["status"] = "waiting_dependency"

    def plan(self, query, extraction, conversation_state=None,
             language="en", hotel_name="the hotel", turn_number=0):
        previous = conversation_state or {}
        previous_tasks = {
            str(task.get("task_id")): task
            for task in previous.get("tasks", [])
            if isinstance(task, dict) and task.get("task_id")
        }
        raw_tasks = extraction.get("tasks") or []
        extraction_source = extraction.get("source", "rules")
        tasks = [
            self._build_task(
                raw, index, query, previous_tasks, extraction_source)
            for index, raw in enumerate(raw_tasks, 1)
        ]
        self._propagate_related_slots(tasks)
        self._apply_dependencies(tasks)
        return self._finalize_plan(
            tasks, extraction, query, language, hotel_name, turn_number)

    def confirm_ready_tasks(self, query, conversation_state=None,
                            language="en", hotel_name="the hotel",
                            turn_number=0):
        previous = conversation_state or {}
        tasks = [
            dict(task) for task in previous.get("tasks", [])
            if isinstance(task, dict)
        ]
        active = [
            task for task in tasks
            if task.get("status") not in {"skipped", "rejected", "deferred"}
        ]
        if not active:
            return None
        if any(task.get("status") != "ready_for_backend" for task in active):
            return None
        if not any(task.get("confirmation_required") for task in active):
            return None
        for task in active:
            task["status"] = "completed"
            task["confirmation_received"] = True
        lang = language if language in {"en", "hi", "hinglish"} else "en"
        primary = active[0]
        plan = {
            "status": "completed",
            "source": "confirmation",
            "tasks": tasks,
            "task_count": len(tasks),
            "active_task_count": len(active),
            "primary_task_id": primary.get("task_id"),
            "active_task_id": primary.get("task_id"),
            "missing_slots": [],
            "confirmation_required": False,
            "requires_backend": any(
                task.get("requires_backend") for task in active),
            "requires_human": any(
                task.get("requires_human") for task in active),
            "next_action": "proceed_with_confirmed_tasks",
            "should_use": True,
            "confirmation_acknowledged": True,
            "response_text": CONFIRM_ACK_TEXT[lang],
        }
        return plan

    def continue_tasks(self, query, conversation_state=None, language="en",
                       hotel_name="the hotel", turn_number=0):
        previous = conversation_state or {}
        tasks = [
            dict(task) for task in previous.get("tasks", [])
            if isinstance(task, dict)
        ]
        if not tasks:
            return None
        active_id = previous.get("active_task_id")
        target = next(
            (task for task in tasks
             if task.get("task_id") == active_id
             and task.get("status") == "needs_slots"),
            None,
        )
        if target is None:
            target = next(
                (task for task in tasks
                 if task.get("status") == "needs_slots"),
                None,
            )
        if target is None:
            return None
        known = dict(target.get("slots") or {})
        required_slots = target.get("required_slots") or list(
            _rule_field(
                self.rules_by_intent.get(target.get("intent")),
                "required_slots", ()) or ())
        missing_before = {
            slot for slot in required_slots if not known.get(slot)
        }
        new_slots = dict(self.slot_extractor(
            query, intent=target.get("intent"), known_slots=known) or {})
        if len(missing_before) == 1:
            missing_slot = next(iter(missing_before))
            if not new_slots.get(missing_slot):
                raw_pending = (query or "").strip()
                bare_value = None
                if missing_slot == "room_number":
                    room_pending = re.fullmatch(
                        r"(?:room\s+(?:number|no\.?|#)?\s*)?"
                        r"#?([A-Za-z0-9-]{1,10})",
                        raw_pending, re.IGNORECASE)
                    if (room_pending
                            and re.search(r"\d", room_pending.group(1))):
                        bare_value = room_pending.group(1)
                elif missing_slot == "reservation_reference":
                    reference_pending = re.search(
                        r"\b([A-Za-z0-9-]{5,})\b", raw_pending)
                    if reference_pending:
                        bare_value = reference_pending.group(1)
                elif missing_slot in (
                        "guest_count", "room_count", "passenger_count"):
                    if re.fullmatch(r"\d+", raw_pending):
                        bare_value = int(raw_pending)
                if bare_value is not None:
                    new_slots[missing_slot] = bare_value
        if not new_slots:
            return None
        applied = {}
        for key, value in new_slots.items():
            if value is None:
                continue
            if known.get(key) and key not in missing_before:
                continue
            known[key] = value
            applied[key] = value
        if not applied:
            return None
        target["slots"] = known
        target["missing_slots"] = [
            slot for slot in required_slots if not known.get(slot)
        ]
        target["status"] = (
            "needs_slots" if target["missing_slots"] else "ready_for_backend")
        shared_room_number = known.get("room_number")
        if shared_room_number:
            for task in tasks:
                if task is target or task.get("status") != "needs_slots":
                    continue
                task_required = task.get("required_slots") or list(
                    _rule_field(
                        self.rules_by_intent.get(task.get("intent")),
                        "required_slots", ()) or ())
                task_slots = dict(task.get("slots") or {})
                if ("room_number" in task_required
                        and not task_slots.get("room_number")):
                    task_slots["room_number"] = shared_room_number
                    task["slots"] = task_slots
                    task["missing_slots"] = [
                        slot for slot in task_required
                        if not task_slots.get(slot)
                    ]
                    task["status"] = (
                        "needs_slots" if task["missing_slots"]
                        else "ready_for_backend")
        next_active = next(
            (task for task in tasks if task.get("status") == "needs_slots"),
            None,
        )
        if next_active is None:
            next_active = next(
                (task for task in tasks
                 if task.get("status") == "ready_for_backend"),
                target,
            )
        extraction = {
            "status": "ok",
            "tasks": tasks,
            "source": "continuation",
            "forced": True,
        }
        plan = self._finalize_plan(
            tasks, extraction, query, language, hotel_name, turn_number)
        plan["active_task_id"] = (
            next_active.get("task_id") if next_active else None)
        plan["should_use"] = True
        return plan

    def _response_for(self, task, language, hotel_name, turn_number):
        rule = self.rules_by_intent.get(task.get("intent"))
        responses = _rule_field(rule, "responses", {}) or {}
        options = responses.get(language) or responses.get("en") or [""]
        text = options[turn_number % len(options)]
        return text.format(hotel_name=hotel_name)

    def response_segments(self, plan, language="en", hotel_name="the hotel",
                          turn_number=0):
        """Return minimal speakable segments whose space-join is the reply.

        Segments are what the pre-rendered speech cache maps individually, so
        multi-intent replies can be assembled from cached clips.
        """
        lang = language if language in {"en", "hi", "hinglish"} else "en"
        tasks = plan.get("tasks") or []
        active = [
            task for task in tasks
            if task["status"] not in {"skipped", "rejected", "deferred"}
        ]
        if plan.get("status") == "emergency":
            emergency = next(
                (task for task in active
                 if task["intent"] == EMERGENCY_INTENT), None)
            if emergency is not None:
                return [
                    self._response_for(
                        emergency, lang, hotel_name, turn_number),
                    DEFER_TEXT[lang],
                ]
        if not active:
            if any(task["status"] == "skipped" for task in tasks):
                return [NEGATION_ACK_TEXT[lang]]
            return [NO_TASK_TEXT[lang]]
        segments = []
        if len(active) > 2:
            segments.append(INTRO_TEXT_MANY[lang])
        elif len(active) > 1:
            segments.append(INTRO_TEXT[lang])
        needs_confirmation = False
        needs_completion_ack = False
        for task in active:
            missing = task.get("missing_slots") or []
            if not missing and task.get("status") == "ready_for_backend":
                needs_completion_ack = True
            else:
                segments.append(
                    self._response_for(task, lang, hotel_name, turn_number))
            if missing:
                labels = SLOT_LABELS[lang]
                slot_text = ", ".join(
                    labels.get(slot, slot) for slot in missing)
                segments.append(
                    MISSING_TEXT[lang].format(slots=slot_text))
            elif (task.get("confirmation_required")
                  and task.get("status") == "ready_for_backend"):
                needs_confirmation = True
        if needs_completion_ack:
            segments.append(ACK_TEXT[lang])
        if needs_confirmation:
            segments.append(CONFIRM_TEXT[lang])
        if plan.get("status") in {
                "clarify_request", "needs_clarification", "waiting_dependency"}:
            segments.append(CLARIFY_TEXT[lang])
        return segments

    def format_response(self, plan, language="en", hotel_name="the hotel",
                        turn_number=0):
        return " ".join(
            self.response_segments(
                plan, language=language, hotel_name=hotel_name,
                turn_number=turn_number))


class MultiIntentPipeline:
    def __init__(self, rules, match_clause, intent_classifier=None,
                 mode=None):
        self.rules = tuple(rules)
        self.deterministic = DeterministicMultiIntentExtractor(match_clause)
        self.planner = MultiIntentPlanner(
            self.rules, intent_classifier=intent_classifier)
        self.mode = (
            mode or os.environ.get("MULTI_INTENT_EXTRACTOR", "rules")
        ).strip().lower()
        self.ollama = (
            OllamaMultiIntentExtractor(self.rules)
            if self.mode in {"ollama", "auto"} else None
        )

    def plan(self, query, conversation_state=None, language="en",
             hotel_name="the hotel", turn_number=0):
        extraction = None
        if self.ollama is not None:
            extraction = self.ollama.extract(query, conversation_state)
            if extraction.get("status") != "ok" or not extraction.get("tasks"):
                extraction = None
        if extraction is None:
            extraction = self.deterministic.extract(query)
        return self.planner.plan(
            query, extraction, conversation_state=conversation_state,
            language=language, hotel_name=hotel_name,
            turn_number=turn_number)

    def confirm_ready_tasks(self, query, conversation_state=None,
                            language="en", hotel_name="the hotel",
                            turn_number=0):
        return self.planner.confirm_ready_tasks(
            query, conversation_state=conversation_state, language=language,
            hotel_name=hotel_name, turn_number=turn_number)

    def continue_tasks(self, query, conversation_state=None, language="en",
                       hotel_name="the hotel", turn_number=0):
        return self.planner.continue_tasks(
            query, conversation_state=conversation_state, language=language,
            hotel_name=hotel_name, turn_number=turn_number)
