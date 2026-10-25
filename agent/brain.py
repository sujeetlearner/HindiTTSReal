# Brain — the LLM interface module of the voice agent.
#
#   Brain(instructions=None, language="hi", model=None)
#   .start_session(instructions, language)   # sets/overrides persona rules
#   .answer_stream(user_text) -> yields str tokens (plain speech only)
#   .hangup_requested                        # True when [HANGUP] was emitted
#   .end_session()
#
# Design (v1, per spec): "will design it later, for now make it simple":
#   * No-instruction mode: answers intelligently, ultra-short.
#   * Instructed mode: users' frontend instructions override the defaults
#     (persona: what to reply/when to reply/when to hang up).
#   * Protocol: Brain may end a turn with the literal token [HANGUP]; the
#     Orchestrator strips it from speech and closes the session.
#   * Streaming (Ollama /api/chat, ndjson) so the Orchestrator can start TTS
#     on the first clause instead of waiting for the full reply.

import json
import os
import re
import time
from datetime import datetime
from typing import Literal
from unicodedata import category
from zoneinfo import ZoneInfo

import requests
from pydantic import BaseModel, Field, ValidationError

# pooled connection to ollama — avoids per-turn TCP handshake (Bluejay #5)
_SESSION = requests.Session()
_SESSION.headers.update({"Connection": "keep-alive"})

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

_BASE_RULES = (
    "You are a friendly, sharp voice agent on a phone call. "
    "FIRST answer the caller's current question in one short sentence — never "
    "repeat or answer your own question. Then, if a next step is needed, ask "
    "ONE short question. At most 2 sentences, under ~22 words. "
    "Plain spoken text only: no markdown, lists, emojis, URLs or bracketed notes. "
    "If the caller speaks English, reply in English. If they speak Hindi or "
    "Hinglish, reply in Hindi written ONLY in Devanagari — including English "
    "loanwords: 'डीलक्स रूम', 'बुकिंग', 'चेक-इन', 'कन्फर्म'. Never put Latin "
    "letters inside a Hindi sentence: the text goes straight into a Hindi "
    "speech engine that mangles mixed scripts. "
    "NEVER use any other language (Korean, Russian, Japanese, French etc.). "
    "If the caller's input reads as noise, symbols, or gibberish, politely ask "
    "them (in {lang_name}) to repeat it — do not improvise a meaning. "
    "Never declare the task finished until every needed detail is gathered and "
    "confirmed with the caller. Append [HANGUP] ONLY when the user has clearly "
    "said goodbye or thanked you and nothing remains; NEVER earlier."
)

_DIGIT_WORDS_HI = {"0": "शून्य", "1": "एक", "2": "दो", "3": "तीन", "4": "चार",
                   "5": "पाँच", "6": "छह", "7": "सात", "8": "आठ", "9": "नौ"}
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


_HIN_ONES = ["शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
             "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह",
             "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस",
             "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस", "इकतीस",
             "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस",
             "अड़तीस", "उनतालीस", "चालीस", "इकतालीस", "बयालीस", "तैंतालीस",
             "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
             "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन",
             "सत्तावन", "अट्ठावन", "उनसठ", "साठ", "इकसठ", "बासठ", "तिरसठ",
             "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर", "सत्तर",
             "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर",
             "सतहत्तर", "अठहत्तर", "उन्यासी", "अस्सी", "इक्यासी", "बयासी",
             "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी",
             "नवासी", "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे",
             "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे"]


def _hin_int_words(n: int) -> str:
    """Indian numeral reading for TTS: 5000 -> पाँच हज़ार, 125 -> एक सौ पच्चीस."""
    if n < 100:
        return _HIN_ONES[n]
    if n < 1000:
        h, r = divmod(n, 100)
        return _HIN_ONES[h] + " सौ" + (" " + _hin_int_words(r) if r else "")
    if n < 100000:
        th, r = divmod(n, 1000)
        return _hin_int_words(th) + " हज़ार" + (" " + _hin_int_words(r) if r else "")
    if n < 10000000:
        lk, r = divmod(n, 100000)
        return _hin_int_words(lk) + " लाख" + (" " + _hin_int_words(r) if r else "")
    cr, r = divmod(n, 10000000)
    return _hin_int_words(cr) + " करोड़" + (" " + _hin_int_words(r) if r else "")


def expand_digits_hi(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text or "")  # Indian 1,25,000 -> 125000
    text = re.sub(
        r"(\d{1,2}):(\d{2})",
        lambda m: (_HIN_ONES[int(m.group(1)) % 12 or 12] + " बजे"
                   if int(m.group(2)) == 0
                   else _HIN_ONES[int(m.group(1)) % 12 or 12] + " बजकर "
                        + (_HIN_ONES[int(m.group(2))] if int(m.group(2)) < 100
                           else m.group(2)) + " मिनट"),
        text)

    def repl(m):
        raw = m.group(0).replace(",", "")
        if "." in raw:  # decimals & codes -> digit-wise (दो पाँच दशमलव...)
            return " ".join("दशमलव" if ch == "." else _DIGIT_WORDS_HI.get(ch, "")
                            for ch in raw if ch == "." or ch in _DIGIT_WORDS_HI)
        try:
            n = int(raw)
        except ValueError:
            return raw
        # short numbers read naturally (पाँच हज़ार); long digit strings
        # (account/PNR/phone) stay digit-wise for clarity
        return _hin_int_words(n) if len(str(n)) <= 6 else " ".join(
            _DIGIT_WORDS_HI.get(ch, "") for ch in str(n))
    return _NUM_RE.sub(repl, text or "")


def expand_digits_for_tts(text: str, lang: str) -> str:
    return expand_digits_hi(text) if lang == "hi" else (text or "")

# speech-safety cleanup: what the Brain may write but TTS must never "read"
_URL_RE = re.compile(r"(https?://|www\.)\S+")
_TAG_RE = re.compile(r"<[^<>]{0,16}>")
_BRACKET_RE = re.compile(r"\[[^\[\]]{0,24}\]")
_SYMBOL_RE = re.compile(r"[*_`#>~|]+")
_HANGUP_RE = re.compile(r"\[?\s*HANGUP\s*\]?", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def speech_text(s: str) -> str:
    """Anything the TTS would stutter on -> clean plain speech."""
    s = _URL_RE.sub(" ", s or "")
    s = _TAG_RE.sub(" ", s)
    s = _BRACKET_RE.sub(" ", s)
    s = _HANGUP_RE.sub(" ", s)
    s = _SYMBOL_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


# a faq_answer matching this was the model ASKING (parroting our flow
# question or requesting details) instead of answering from policy
_ANSWERLESS_RE = re.compile(
    r"\?|^(?:कृपया\s*(?:बताइए|कहिए|समझाइए)|कौन\s+सा|कितने|कब|कहाँ|बताइए|"
    r"please (?:tell|share|confirm)|which (?:room|one)|how many|"
    r"what is the guest)", re.IGNORECASE)

# explicit booking-entry content: at the idle stage a booking intent with
# THESE words (or with extracted slots) enters the flow — anything vaguer
# ("haan ji", "hello") gets the intent question instead of an unsolicited
# room question (CASE A of the double-question brief)
_ENTRY_RE = re.compile(
    r"\b(book(?:ing|ed)?|reserve|reservation|rooms?|suite|stays?|nights?|"
    r"deluxe|family|executive|kamra(?:e)?)\b"
    r"|बुक|कमरा|कमरे|रिज़र्व|रूम|रात|रातें|रातों|रुकना|डीलक्स|फैमिली"
    r"|एक्ज़ीक्यूटिव", re.IGNORECASE)

# room words in the utterance — used only while the flow is waiting for
# the room field, so a price question during the nights wait can never
# silently reassign the booking
_ROOM_PATTERNS = {
    "deluxe": re.compile(r"\bdeluxe\b|डीलक्स", re.IGNORECASE),
    "family": re.compile(r"\bfamily\b|फैमिली|फॅमिली", re.IGNORECASE),
    "executive": re.compile(
        r"\bexecutive\b|एक्ज़ीक्यूटिव|एक्जीक्यूटिव|एकजीक्यूटिव",
        re.IGNORECASE),
}

# name captured only when the utterance itself marks a name turn — a faq
# turn must never smuggle a fabricated guest name into the booking
_NAME_MARKER_RE = re.compile(r"\bnaam\b|\bname\b|नाम", re.IGNORECASE)

# explicit night counts spoken by the caller — Python owns arithmetic, so an
# utterance number beats the model's extraction (observed flake: "do raat"
# extracted as nights=1, which silently under-quoted the booking)
_NIGHT_NOUN_RE = re.compile(
    r"raat(?:en|o|ees)?|nights?|\u0930\u093e\u0924(?:\u0947\u0902|\u094b\u0902)?"
    r"|\u0928\u093e\u0907\u091f\u094d\u0938?", re.IGNORECASE)
# signals that a post-confirm gratitude line is really a new question/booking
_END_CONTENT_RE = re.compile(
    r"\?|\b(kya|kab|kitna|kitne|kaun|kaise|which|what|when|where|why|how)\b"
    r"|\u0915\u094d\u092f\u093e|\u0915\u092c|\u0915\u093f\u0924\u0928|"
    r"\u0915\u094c\u0928|\u0915\u0948\u0938\u0947"
    r"|\b(price|rate|check-?in|parking|wifi|breakfast|pool|room|suite)\b"
    r"|\u0930\u0947\u091f|\u0926\u0930|\u092a\u093e\u0930\u094d\u0915\u093f\u0902\u0917|"
    r"\u0915\u092e\u0930\u093e",
    re.IGNORECASE)
_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "ek": 1, "do": 2, "tin": 3, "teen": 3, "char": 4, "chaar": 4,
    "paanch": 5, "panch": 5, "chhe": 6, "che": 6, "chah": 6, "saat": 7,
    "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12,
    "terah": 13, "pandrah": 15, "solah": 16, "atharah": 18, "bees": 20,
    "\u090f\u0915": 1, "\u0926\u094b": 2, "\u0924\u0940\u0928": 3,
    "\u091a\u093e\u0930": 4, "\u092a\u093e\u0902\u091a": 5,
    "\u092a\u0902\u091a": 5, "\u091b\u0939": 6, "\u091b\u0947": 6,
    "\u0938\u093e\u0924": 7, "\u0906\u0910\u0920": 8, "\u0928\u094c": 9,
    "\u0926\u0938": 10,
}


def collapse_repeats(s: str) -> str:
    """Merge words repeated in a row ('अप अप अप हाँ' -> 'अप हाँ').

    XTTS turns such loops into long stuttering audio, and LLM/whisper
    degenerate runs produce them, so callers apply this defensively."""
    out, prev = [], "\0"
    for w in str(s or "").split():
        if w != prev:
            out.append(w)
        prev = w
    return " ".join(out)


_OPEN, _CLOSE = "<think>", "</think>"


def filter_thinking(tokens):
    """Stream-filter `<think> … `</think> spans that qwen3 emits (token boundaries
    often split the tags). Yields the speakable slices only."""
    hold = ""
    thinking = False
    for tok in tokens:
        hold += tok
        while True:
            if thinking:
                i = hold.find(_CLOSE)
                if i >= 0:
                    hold = hold[i + len(_CLOSE):]
                    thinking = False
                    continue
                if len(hold) > len(_CLOSE) - 1:
                    hold = hold[-(len(_CLOSE) - 1):]
                break
            j = hold.find(_OPEN)
            if j >= 0:
                out, hold, thinking = hold[:j], hold[j + len(_OPEN):], True
                if out:
                    yield out
                continue
            k = hold.find("<")
            if k >= 0:
                part = hold[k:]
                if part == _OPEN[:len(part)] and len(part) < len(_OPEN):
                    safe, hold = hold[:k], hold[k:]
                    if safe:
                        yield safe
                    break
                safe, hold = hold[:k + 1], hold[k + 1:]
                if safe:
                    yield safe
                continue
            if hold:
                yield hold
                hold = ""
            break
    # trailing partial tag junk is intentionally dropped



# ---- structured decision contract (redesign sections 8-9) -------------------
# The model returns ONE validated decision object; Python owns the flow.

SYSTEM_PROMPT = """You are the language-understanding component of a voice booking agent for a hotel.
Identify the caller's intent and extract explicitly stated booking details from the latest utterance.

RULES:
1. Extract only what the latest utterance supports. Never invent nights, names, room types, prices or availability. If a value is ambiguous or unclear, leave that slot null.
2. Use booking_state and previous_agent_question only to interpret references ("change that to three", "yes"); extract only this turn's content. A correction updates the named field — it is never a new booking.
3. Questions about price, rates, cost, total, or availability use ask_price / ask_availability (not faq) and extract any mentioned room as a slot. Questions about check-in or check-out TIMES, breakfast, parking, wifi, pool, cancellation or any other policy/facility are faq — never ask_price.
4. faq_answer is used only when intent is faq: answer ONLY from business_policy and verified_facts; if the information is not there, say it needs to be checked. Max 2 short sentences, spoken style, no lists, markdown, emojis or bracket notes. It is always a short factual STATEMENT — never a question, never a request for the caller to provide details (the system asks its own flow questions). Never describe your own process, the schema or the booking state in natural language.
5. faq_answer must be written entirely in response_language. Hindi means Devanagari only, including loanwords (डीलक्स रूम, बुकिंग, चेक-इन) — never Latin letters inside Hindi. Keep guest names exactly as the caller wrote them, same letters and script.
6. You never confirm, cancel, price-calculate or end the call: Python owns the flow. Return only the output matching the schema.
7. An utterance that adds no booking detail, asks no clear question and confirms nothing ("kuch din ke liye", "haan", "haan ji", "ok", "theek hai", "ji", an unclear mumble) is NOT faq: use booking with all slots null. The system will re-ask the pending question itself."""


class SlotUpdate(BaseModel):
    """Only new or explicitly corrected information from this turn."""
    model_config = {"extra": "forbid"}
    room_type: Literal["deluxe", "family", "executive"] | None = None
    nights: int | None = Field(default=None, ge=1, le=365)
    name: str | None = Field(default=None, max_length=60)


class BrainDecision(BaseModel):
    model_config = {"extra": "forbid"}
    intent: Literal["booking", "change_booking", "ask_price",
                    "ask_availability", "faq", "confirm", "cancel",
                    "handoff", "greeting", "unknown"]
    slots: SlotUpdate = Field(default_factory=SlotUpdate)
    faq_answer: str = Field(default="", max_length=200)


def _flat_schema() -> dict:
    """Ollama's schema parser drops $ref/$defs (nested SlotUpdate vanished),
    so inline every definition before handing the schema over."""
    sc = BrainDecision.model_json_schema()
    defs = sc.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs.get(node["$ref"].rsplit("/", 1)[-1], {}))
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(x) for x in node]
        return node

    sc = resolve(sc)
    # Pydantic marks defaulted fields optional and the model then silently
    # omits `slots` — force every key so the grammar requires it
    sc["required"] = ["intent", "slots", "faq_answer"]
    sc["properties"]["slots"]["required"] = ["room_type", "nights", "name"]
    return sc


class BookingState:
    """The reservation itself — independent of chat history (section 9).

    The guest name carries metadata because STT routinely mangles proper
    nouns: status separates "never provided" from "asked but the transcript
    was unusable" from "captured cleanly". Language switches, FAQ detours and
    history truncation never touch this object."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.room_type = None
        self.nights = None
        self.name = None
        self.name_status = "missing"    # missing | uncertain | confirmed
        self.name_source = None         # caller | profile
        self.name_raw = None            # last stored attempt (diagnostics)
        self.stage = "idle"  # idle -> collect -> awaiting_confirm -> confirmed
        self.last_asked = None   # which field the last question targeted
        self.ask_streak = 0      # consecutive asks of that same field

    def pick(self, field: str) -> int:
        """Variant index for questions: two identical asks are fine, the
        third consecutive one rotates to the alternate phrasing so a vague
        caller never hears the exact same sentence three times in a row."""
        if self.last_asked == field:
            self.ask_streak += 1
        else:
            self.last_asked = field
            self.ask_streak = 0
        return 0 if self.ask_streak <= 1 else (self.ask_streak - 1) % 2

    @property
    def complete(self) -> bool:
        # an uncertain name never completes the form — the flow asks a
        # targeted clarification instead of quoting back a garbled noun
        return (bool(self.room_type and self.nights and self.name)
                and self.name_status == "confirmed")

    def as_dict(self) -> dict:
        return {"room_type": self.room_type, "nights": self.nights,
                "name": self.name, "stage": self.stage,
                "name_status": self.name_status}


def _name_uncertain(nm: str) -> bool:
    """Heuristic: obvious proper-noun garbage (word salad, overlong tokens)
    is held for clarification rather than treated as a confirmed name."""
    words = nm.split()
    if not words or len(words) > 4:
        return True
    return any(len(w) > 18 for w in words)


_DEFAULT_ROOMS = [
    {"id": "deluxe", "hi": "डीलक्स गार्डन व्यू", "en": "Deluxe garden view",
     "price": 2500},
    {"id": "family", "hi": "फैमिली सूट", "en": "Family suite", "price": 4000},
    {"id": "executive", "hi": "एक्ज़ीक्यूटिव सूट", "en": "Executive suite",
     "price": 6000},
]

# deterministic spoken replies — logic lives here, not in generated text
_T = {
    "hi": {
        "ask_room": "कौन सा कमरा चाहिए — डीलक्स गार्डन व्यू, फैमिली सूट या "
                    "एक्ज़ीक्यूटिव सूट?",
        "ask_room2": "बताइए, कौन सा कमरा लेंगे — डीलक्स गार्डन व्यू, फैमिली "
                     "सूट या एक्ज़ीक्यूटिव सूट?",
        "ask_nights": "कितनी रातों के लिए बुक करनी है?",
        "ask_nights2": "कितनी रातों के लिए रुकेंगे?",
        "ask_name": "मेहमान का नाम क्या है?",
        "ask_name2": "मेहमान का पूरा नाम बताइए?",
        "clarify_name": "नाम एक बार धीरे-धीरे बताइए?",
        "clarify_name2": "दोबारा से, धीरे-धीरे — मेहमान का नाम क्या है?",
        "quote": "कुल {nights} रात का {total} रुपये। बुकिंग कन्फर्म करूँ?",
        "quote2": "बुकिंग पक्की करें? कुल {nights} रात का {total} रुपये।",
        "confirmed": "{name} जी, बुकिंग कन्फर्म हो गई है — {room}, {nights} "
                     "रात, कुल {total} रुपये। धन्यवाद!",
        "confirmed2": "पक्का हो गया, {name} जी — {room}, {nights} रात, "
                      "कुल {total} रुपये।",
        "not_yet": "अभी बुकिंग पक्की नहीं हुई है।",
        "cancel_pending": "ठीक है, बुकिंग रद्द कर रही हूँ। कुछ और मदद करूँ?",
        "cancel_none": "कोई बुकिंग दर्ज नहीं है। नई बुकिंग बनाऊँ?",
        "handoff": "एक मिनट, मैं आपको हमारे मैनेजर से जोड़ती हूँ।",
        "unknown": "माफ़ कीजिए, समझ नहीं आया। कृपया दोबारा बताइए।",
        "greeting": "नमस्ते! मैं आपकी क्या मदद कर सकती हूँ?",
        "want_booking": "क्या आप बुकिंग करना चाहते हैं या कोई जानकारी चाहिए?",
        "price": "{room} {price} रुपये प्रति रात है।",
        "availability": "उपलब्धता चेक करके बताती हूँ।",
        "thanks": "धन्यवाद, आपसे बात करके अच्छा लगा।",
    },
    "en": {
        "ask_room": "Which room would you like — Deluxe garden view, Family "
                    "suite, or Executive suite?",
        "ask_room2": "Tell me which room you'd like — Deluxe garden view, "
                     "Family suite, or Executive suite?",
        "ask_nights": "How many nights would you like to book?",
        "ask_nights2": "And how many nights will you stay?",
        "ask_name": "What is the guest's name?",
        "ask_name2": "May I have the guest's full name?",
        "clarify_name": "Could you say the name once more, slowly?",
        "clarify_name2": "Once more please, slowly — what is the guest's name?",
        "quote": "That is {total} rupees for {nights} nights. Shall I confirm "
                 "the booking?",
        "quote2": "Shall I confirm? {total} rupees for {nights} nights.",
        "confirmed": "{name}, your booking is confirmed — {room}, {nights} "
                     "nights, total {total} rupees. Thank you!",
        "confirmed2": "All set, {name} — {room} for {nights} nights, "
                      "{total} rupees total.",
        "not_yet": "The booking isn't confirmed yet.",
        "cancel_pending": "Alright, I've cancelled that. Anything else I can "
                          "help with?",
        "cancel_none": "There is no booking to cancel. Shall I make a new one?",
        "handoff": "One moment, I'll connect you to our manager.",
        "unknown": "Sorry, I didn't get that. Could you repeat?",
        "greeting": "Hello! How can I help you?",
        "want_booking": "Would you like to book a room, or do you need some "
                        "information?",
        "price": "{room} is {price} rupees per night.",
        "availability": "Let me check the availability and get back to you.",
        "thanks": "Thank you, it was good talking to you.",
    },
}


class Brain:
    """Pluggable LLM interface. Subclasses implement answer_stream()."""

    def __init__(self, language: str = "hi", instructions: str | None = None):
        self.language = language
        self.instructions = instructions
        self.history: list[dict] = []
        self.hangup_requested = False
        self.speakable_text = ""  # full reply with [HANGUP] removed

    # -- session ---------------------------------------------------------------
    def start_session(self, instructions: str | None, language: str | None = None):
        if instructions is not None:
            self.instructions = instructions
        if language:
            self.language = language
        self.history = []
        self.hangup_requested = False

    def end_session(self):
        self.history = []
        self.hangup_requested = False

    # -- main -------------------------------------------------------------------
    _FAREWELL_RE = re.compile(
        r"(अलविदा|अलवीदा|alvida|bye|goodbye|good\s*night|see\s*you|that'?s\s+all|"
        r"call\s*end|कॉल\s*बंद|रख\s*सकते|कॉल रख)",
        re.IGNORECASE)
    # pure-gratitude endings: after a confirmed booking these end the call
    # even when the model mis-classifies the intent (e.g. caller says
    # "धन्यवाद!" -> decision says booking -> apology instead of goodbye)
    _GRA = frozenset({
        "धन्यवाद", "धन्यवादजी", "धन्यवाद जी", "शुक्रिया", "शुक्रिया जी",
        "thanks", "thank", "thx", "dhanyavad", "dhanyavaad", "dhanyawad",
        "shukriya", "shukriyaa",
    })
    _POLITE = frozenset({
        "ji", "haan", "ok", "okay", "theek", "hai", "chalo", "bas", "bahut",
        "very", "much", "sir", "madam", "bhaiya", "dear", "please",
    })

    # every word allowed in a pure yes/confirm utterance; STRONG must
    # contain at least one real affirmative for _confirm_only to be True
    _CONFIRM_TOKENS = frozenset({
        "ji", "haan", "han", "yes", "yep", "ok", "okay", "sure", "bilkul",
        "theek", "hai", "chaliye", "chalo", "confirm", "confirmation",
        "karo", "kar", "do", "kardo", "pukka", "done",
        "\u091c\u0940", "\u0939\u093e\u0901", "\u0920\u0940\u0915",
        "\u0939\u0948", "\u0915\u0928\u094d\u092b\u0930\u094d\u092e",
        "\u0915\u0930\u094b", "\u0915\u0930", "\u0926\u094b",
        "\u091a\u0932\u093f\u090f", "\u092a\u0915\u094d\u0915\u093e",
    })
    _CONFIRM_STRONG = frozenset({
        "ji", "haan", "han", "yes", "yep", "confirm", "confirmation",
        "karo", "kardo", "pukka", "done",
        "\u091c\u0940", "\u0939\u093e\u0901", "\u0915\u0928\u094d\u092b\u0930\u094d\u092e",
        "\u0915\u0930\u094b", "\u092a\u0915\u094d\u0915\u093e",
    })

    @classmethod
    def _tokens(cls, text: str) -> list[str]:
        # \w shreds Devanagari (matras/virama are not word chars) — split on
        # whitespace/punctuation and the Hindi danda, keeping words intact
        return [w for w in re.split(
            r"[\s,!.?:;\"'()\-\u0964\u0965]+", (text or "").lower()) if w]

    @classmethod
    def _thanks_only(cls, text: str) -> bool:
        """True when the utterance is ONLY gratitude plus politeness words."""
        words = cls._tokens(text)
        return (bool(words)
                and any(w in cls._GRA for w in words)
                and all(w in cls._GRA or w in cls._POLITE for w in words))

    @classmethod
    def _confirm_only(cls, text: str) -> bool:
        """True for pure yes/confirm utterances ("ji haan confirm karo")."""
        words = cls._tokens(text)
        return (bool(words)
                and any(w in cls._CONFIRM_STRONG for w in words)
                and all(w in cls._CONFIRM_TOKENS for w in words))

    @classmethod
    def _graceful_end(cls, text: str) -> bool:
        """True for closing turns after a confirmed booking: pure gratitude
        OR gratitude plus small talk, but never a question or new detail —
        observed: caller 'धन्यवाद, आपका सहयोग...' was answered as faq in the
        wrong language, which triggered the engine fallback line."""
        if cls._thanks_only(text):
            return True
        words = cls._tokens(text)
        if not any(w in cls._GRA for w in words):
            return False
        return not _END_CONTENT_RE.search((text or "").lower())

    @classmethod
    def _utter_nights(cls, text: str) -> int | None:
        """Night count explicitly spoken by the caller, else None."""
        toks = re.findall(r"[\w\u0900-\u0963\u0966-\u097F]+",
                          (text or "").lower())
        for i, t in enumerate(toks):
            n = _NUM_WORDS.get(t)
            if n is None and t.isascii() and t.isdigit():
                n = int(t)
            if not n or not 1 <= n <= 30:
                continue
            window = toks[max(0, i - 2):i + 3]
            if any(_NIGHT_NOUN_RE.search(w) for w in window):
                return n
        return None

    @classmethod
    def _utter_room(cls, text: str) -> str | None:
        """Room type explicitly named by the caller, else None."""
        for rid, pat in _ROOM_PATTERNS.items():
            if pat.search(text or ""):
                return rid
        return None

    def answer_stream(self, user_text: str):
        """Yield speakable tokens; sets self.hangup_requested + speakable_text.

        Handles models that emit <think> spans and hangup tokens that may
        arrive split across tokens ("[HANG", "UP]") — partial hangup text is
        held back so the TTS never reads bracket junk.
        """
        self.hangup_requested = False
        raw_out = []
        hangup = False
        yielded = 0
        for tok in filter_thinking(self._generate(user_text)):
            raw_out.append(tok)
            joined = "".join(raw_out)
            if not hangup and _HANGUP_RE.search(joined):
                hangup = True
            clean = _HANGUP_RE.split(joined)[0].rstrip(" [")
            if clean.startswith("["):
                clean = clean[1:]
            m = re.search(r"\[[^\[\]]{0,7}$", clean)
            holdback = m.group(0) if (m and "HANGUP" not in m.group(0).upper()) else ""
            usable = clean[:len(clean) - len(holdback)]
            safe = usable[yielded:]
            if safe:
                yielded = len(usable)
                yield safe
        clean = _HANGUP_RE.split("".join(raw_out))[0].rstrip(" [")
        if clean.startswith("["):
            clean = clean[1:]
        self.speakable_text = clean
        if not hangup and len(clean) > yielded:  # flush anything held back
            yield clean[yielded:]
        # deterministic farewell gate: models hang up way too eagerly, so a
        # [HANGUP] is honored only when the caller actually said goodbye
        self.hangup_requested = bool(
            hangup and self._FAREWELL_RE.search(user_text or ""))
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": self.speakable_text})
        self.history = self.history[-8:]

    def _generate(self, user_text: str):  # pragma: no cover - abstract
        raise NotImplementedError

    def _system_prompt(self) -> str:
        lang_name = {"hi": "Hindi (Devanagari script)",
                     "en": "English"}.get(self.language, "English")
        rules = _BASE_RULES.format(lang_name=lang_name)
        if self.instructions and self.instructions.strip():
            rules += ("\nOVERRIDING INSTRUCTIONS FROM THE CALL OWNER (follow these "
                      "first, they define what/how to reply and when to end the call):\n"
                      f"{self.instructions.strip()}")
        else:
            rules += ("\nNo special instructions provided: think for yourself and "
                      "answer as intelligently and briefly as possible.")
        if (self.model if hasattr(self, "model") else "").startswith("qwen3"):
            rules += "\n/no_think"   # qwen3 soft-switch: reply directly, no <think> spans
        return rules


class OllamaBrain(Brain):
    def __init__(self, language="hi", instructions=None,
                 model: str | None = None, temperature: float = 0.35,
                 max_tokens: int = 100, rooms=None):
        super().__init__(language, instructions)
        self.model = model or os.environ.get("AGENT_MODEL", self._autodetect())
        self.temperature = temperature      # fallback streaming path only
        self.max_tokens = max_tokens
        self.rooms = self._norm_rooms(rooms)
        self.state = BookingState()
        self.structured = os.environ.get("AGENT_STRUCT", "1") != "0"
        self.last_intent: str | None = None
        self.last_timings: dict = {"llm_start_ms": 0.0, "llm_ttft_ms": None,
                                   "decision_ms": None}
        self._prev_q = ""
        self._prev_a = ""

    @staticmethod
    def _norm_rooms(rooms) -> list[dict]:
        out = []
        for r in (rooms or []):
            try:
                if (r.get("id") in ("deluxe", "family", "executive")
                        and isinstance(r.get("price"), int)):
                    out.append({"id": r["id"], "hi": r.get("hi") or r["id"],
                                "en": r.get("en") or r["id"],
                                "price": r["price"]})
            except AttributeError:
                continue
        return out or list(_DEFAULT_ROOMS)

    def start_session(self, instructions=None, language=None):
        super().start_session(instructions, language)
        self.state.reset()
        self._prev_q = ""
        self._prev_a = ""

    # ---- structured decision (sections 8-9) ---------------------------------
    def _room(self, rid):
        for r in self.rooms:
            if r["id"] == rid:
                return r
        return None

    def _label(self, rid) -> str:
        r = self._room(rid)
        return (r or {}).get(self.language) or (r or {}).get("en") or ""

    def _fmt(self, st: BookingState) -> dict:
        r = self._room(st.room_type) or {}
        total = int(r.get("price", 0)) * int(st.nights or 0)
        return {"room": r.get(self.language) or r.get("en") or "",
                "nights": int(st.nights or 0), "total": total,
                "name": st.name or ""}

    def _price_menu(self, T) -> str:
        if self.language == "hi":
            items = ", ".join(f"{r['hi']} {r['price']}" for r in self.rooms)
            return f"कौन सा कमरा चाहिए — {items} रुपये प्रति रात?"
        items = ", ".join(f"{r['en']} {r['price']}" for r in self.rooms)
        return f"Which room would you like — {items} rupees per night?"

    def _flow_q(self, st: BookingState, T) -> str:
        """Next genuinely missing field — never re-asks a confirmed name,
        asks a targeted clarification when the last name attempt was
        unusable, and records which field is pending for the next turn."""
        if not st.room_type:
            v = st.pick("room")
            return T["ask_room2"] if v else T["ask_room"]
        if not st.nights:
            v = st.pick("nights")
            return T["ask_nights2"] if v else T["ask_nights"]
        if st.name_status != "confirmed":
            v = st.pick("name")
            if st.name_status == "uncertain":
                return T["clarify_name2"] if v else T["clarify_name"]
            return T["ask_name2"] if v else T["ask_name"]
        return ""

    def _pending_field(self) -> str | None:
        """The field the flow is currently waiting for (mirrors _flow_q
        order) — None outside the collect stage or when the form is done.
        Used to recognise an ANSWER to our own pending question even when
        the model mis-classifies the turn."""
        st = self.state
        if st.stage != "collect":
            return None
        if not st.room_type:
            return "room"
        if not st.nights:
            return "nights"
        if st.name_status != "confirmed":
            return "name"
        return None

    def _decision_stream(self, payload: dict):
        """POST /api/chat with stream=True, assemble the JSON delta stream.

        Streaming does not shorten validation (the full object must arrive
        before BrainDecision is parsed — never speak partial JSON), but it
        gives us the real first-token time (t2) for the turn metrics and
        avoids one long-lived blocking read on the request thread.
        Returns (raw_text, ttft_s, total_s)."""
        t0 = time.perf_counter()
        r = _SESSION.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": self.model,
                  "messages": [{"role": "system", "content": payload["system"]},
                               {"role": "user", "content": payload["user"]}],
                  "format": _flat_schema(),
                  "stream": True,
                  "keep_alive": "30m",
                  "options": {"temperature": 0.1,
                              "repeat_penalty": 1.05,
                              "num_predict": 180,
                              "num_ctx": int(os.environ.get("AGENT_CTX", "2048"))}},
            stream=True, timeout=(3, 90))
        r.raise_for_status()
        parts: list[str] = []
        ttft = None
        for line in r.iter_lines():
            if not line:
                continue
            obj = json.loads(line)
            tok = (obj.get("message") or {}).get("content", "")
            if tok:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(tok)
            if obj.get("done"):
                break
        total = time.perf_counter() - t0
        if ttft is None:
            ttft = total
        return "".join(parts), ttft, total

    def _generate_decision(self, user_text: str) -> BrainDecision:
        """One validated decision object — never raw text into TTS."""
        payload = {
            "reference_date":
                datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat(),
            "business_policy": self.instructions or "",
            "verified_facts": {"rooms": self.rooms},
            "booking_state": self.state.as_dict(),
            "previous_agent_question": self._prev_q,
            "previous_agent_reply": self._prev_a,
            "latest_utterance": user_text,
            "response_language": ("Hindi (Devanagari script)"
                                  if self.language == "hi" else "English"),
        }
        t0 = time.perf_counter()
        # diagnostics: the exact text the model sees (requirement: log the
        # transcript before it enters the LLM — truncated, may contain PII)
        print(f"[brain] in lang={self.language} text={user_text[:64]!r}",
              flush=True)
        self.last_timings = {"llm_start_ms": 0.0, "llm_ttft_ms": None,
                             "decision_ms": None}
        try:
            raw, ttft, total = self._decision_stream(
                {"system": SYSTEM_PROMPT, "user": json.dumps(
                    payload, ensure_ascii=False)})
            self.last_timings = {"llm_start_ms": 0.0,
                                 "llm_ttft_ms": round(ttft * 1000),
                                 "decision_ms": round(total * 1000)}
            print(f"[brain] ttft={ttft*1000:.0f}ms decision={total*1000:.0f}ms",
                  flush=True)
            d = BrainDecision.model_validate_json(raw)
            slots = d.slots.model_dump()
            if slots.get("name"):        # PII redacted in logs by default
                slots["name"] = slots["name"][:1] + "***"
            print(f"[brain] decision intent={d.intent} slots={slots} "
                  f"gen={int((time.perf_counter()-t0)*1000)}ms", flush=True)
            self.last_intent = d.intent
            return d
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            # never speak malformed output — log the shape, not the utterance
            print(f"[brain] decision invalid: {type(e).__name__}: "
                  f"{str(e)[:140]}", flush=True)
            return BrainDecision(intent="unknown")
        except Exception as e:
            print(f"[brain] decision error: {type(e).__name__}: "
                  f"{str(e)[:140]}", flush=True)
            return BrainDecision(intent="unknown")

    def _compose_reply(self, d: BrainDecision, user_text: str) -> str:
        """Python-owned dialogue: apply validated slots, run the flow,
        decide every business action. Deterministic text out."""
        T = _T.get(self.language, _T["en"])
        st = self.state
        u = d.slots
        changed = False
        # whether the previous question was asking for the name — a failed
        # extraction on that turn means the transcript was unusable, which
        # is "uncertain", not "missing" (the caller did attempt a name)
        was_asking_name = (st.last_asked == "name")

        def _confirmed_msg() -> str:
            # repeated post-confirm acks must not echo verbatim 3x
            tpl = (T["confirmed2"] if st.pick("confirmed")
                   else T["confirmed"])
            return tpl.format(**self._fmt(st))
        # only booking-relevant intents may mutate state; an omitted field
        # never erases an existing one, and nulls from the model are ignored
        if d.intent in ("booking", "change_booking", "ask_price",
                        "ask_availability"):
            # `changed` must mean an ACTUAL value change — models echo the
            # full slot set on every turn, and treating an identical echo
            # as a modification re-opened confirmed bookings (observed:
            # post-confirm "dhanyavad" -> echo -> re-quote of a done deal)
            if u.room_type is not None and self._room(u.room_type) is not None:
                if st.room_type != u.room_type:
                    st.room_type = u.room_type
                    changed = True
            if u.nights is not None and 1 <= u.nights <= 365:
                if st.nights != int(u.nights):
                    st.nights = int(u.nights)
                    changed = True
            if u.name:
                # keep letters AND combining marks — .isalpha() drops
                # Devanagari matras (सुजीत -> सजत), mangling every name
                nm = collapse_repeats("".join(
                    c for c in u.name
                    if category(c)[0] in ("L", "M") or c.isspace()).strip())
                if 1 <= len(nm) <= 40:
                    # never fuzzy-match or guess: store exactly what the
                    # model heard, flagged when it looks like word salad
                    if nm != st.name:
                        changed = True
                    st.name = nm
                    st.name_raw = nm
                    st.name_source = "caller"
                    st.name_status = ("uncertain" if _name_uncertain(nm)
                                      else "confirmed")
                elif was_asking_name:
                    # a name turn whose value cleaned to nothing is an
                    # unusable transcript — never invent a replacement
                    st.name_status = "uncertain"
            elif was_asking_name and d.intent in ("booking", "change_booking"):
                # asked for the name, nothing extractable came back:
                # keep name unset but mark it for a targeted re-ask
                st.name_status = "uncertain"

        # a booking/change after confirmation modifies the live booking:
        # re-open the flow so the changed numbers get re-quoted, never a
        # silent overwrite of a confirmed reservation
        if (st.stage == "confirmed" and changed
                and d.intent in ("booking", "change_booking")):
            st.stage = "awaiting_confirm"

        # --- idle: the flow begins only when the caller engages it ---------
        # A greeting, a vague yes or an unrelated first turn must never
        # fire a booking question (CASE A: "Hello" -> greeting + ask_room).
        # Second consecutive vague turn -> engage anyway, no want_booking loop.
        if (st.stage == "idle"
                and d.intent in ("booking", "change_booking", "confirm")):
            entering = (d.intent in ("booking", "change_booking")
                        and (u.room_type is not None or u.nights is not None
                             or bool(u.name)
                             or bool(_ENTRY_RE.search(user_text or ""))))
            if not entering:
                st.pick("entry")
                if st.ask_streak < 1:
                    return T["want_booking"]
                st.stage = "collect"   # asked once already — start the flow
            else:
                st.stage = "collect"

        # --- business actions are controlled by Python, not the model ------
        if d.intent == "cancel":
            had = st.room_type or st.nights or st.name
            st.reset()
            return T["cancel_pending"] if had else T["cancel_none"]
        if d.intent == "handoff":
            return T["handoff"]
        if d.intent == "confirm":
            if st.stage == "awaiting_confirm" and st.complete:
                st.stage = "confirmed"
                return _confirmed_msg()
            if st.stage == "confirmed":
                # confirming twice is harmless — restate, never apologize
                return _confirmed_msg()
            if st.stage == "collect":
                # "yes" with nothing pending must never create a booking
                return (T["not_yet"] + " "
                        + (self._flow_q(st, T) or T["unknown"]))
            return T["unknown"]

        # post-confirm echoes and bare yeses restate the confirmation —
        # a done deal never draws a "unknown" apology (observed: the model
        # echoing the same slots after "dhanyavad" reopened the booking)
        if (st.stage == "confirmed" and not changed
                and (d.intent in ("booking", "change_booking")
                     or self._confirm_only(user_text))):
            return _confirmed_msg()

        # --- answer part ----------------------------------------------------
        ans = None
        if d.intent == "greeting":
            ans = T["greeting"]
        elif d.intent == "ask_price":
            if st.room_type:
                ans = T["price"].format(room=self._label(st.room_type),
                                        price=self._room(st.room_type)["price"])
            else:
                ans = self._price_menu(T)
        elif d.intent == "ask_availability":
            ans = T["availability"]
        elif d.intent in ("booking", "change_booking"):
            ans = None                      # the flow question says it all
        elif d.intent == "faq":
            faq = speech_text(collapse_repeats(d.faq_answer or ""))[:180].strip()
            if not faq:
                ans = T["unknown"]
            elif _ANSWERLESS_RE.search(faq):
                # the model ASKED instead of answering (parroting our flow
                # question) — dropping it means exactly ONE question is spoken
                ans = None
            else:
                ans = faq
        else:
            ans = T["unknown"]

        # a greeting is terminal: greet only, never chain the next flow
        # question (the old ans+q path turned a fresh "Hello" into
        # greeting + ask_room — CASE A of the double-question brief)
        if d.intent == "greeting":
            return ans or T["greeting"]

        if st.stage == "idle":
            if d.intent == "unknown":
                # garbage in, apology out — never an unsolicited room ask
                return ans or T["unknown"]
            # faq / ask_price / ask_availability: answer it, and only now
            # let the flow ask its first question
            st.stage = "collect"

        # --- required details determine the next question -------------------
        def _quote() -> str:
            tpl = T["quote2"] if st.pick("quote") else T["quote"]
            return tpl.format(**self._fmt(st))

        q = ""
        if st.stage != "confirmed":
            if st.complete:
                if st.stage != "awaiting_confirm" or changed:
                    st.stage = "awaiting_confirm"
                    q = _quote()
                elif d.intent in ("faq", "ask_price", "ask_availability",
                                  "booking", "change_booking"):
                    # detour or vague turn while a confirmation is pending:
                    # answer (if any), then restate the pending question so
                    # the caller can return — never a bare apology, never
                    # silence about the booking still awaiting confirmation
                    q = _quote()
            else:
                q = self._flow_q(st, T)

        if ans and q and ans != q:
            return ans + " " + q
        return ans or q or T["unknown"]

    def _apply_python_guards(self, user_text: str, d: BrainDecision) -> None:
        """Correct observed model flakes before rendering — the utterance
        owns numbers, and a pure yes at a pending confirmation IS confirm."""
        text = user_text or ""
        # 1) caller says a night count -> it wins over model extraction
        if d.intent in ("booking", "change_booking", "ask_price",
                        "ask_availability"):
            u = self._utter_nights(text)
            if u is not None and u != d.slots.nights:
                print(f"[brain] guard nights {d.slots.nights}->{u} "
                      f"text={text[:40]!r}", flush=True)
                d.slots.nights = u
        # 2) pending-question ownership (CASE B of the double-question brief):
        #    the flow is waiting for one specific field and the caller's
        #    ANSWER arrived as faq/unknown — the utterance still owns it.
        #    Capture the utterance-grounded value so the SAME question is
        #    never asked twice; a real policy answer in the same turn is
        #    still spoken (faq kept), otherwise act on it as a booking step.
        if d.intent in ("faq", "unknown") and self.state.stage == "collect":
            pend = self._pending_field()
            got = None
            if pend == "nights":
                got = self._utter_nights(text)
            elif pend == "room":
                got = self._utter_room(text)
            elif pend == "name":
                got = (d.slots.name
                       if (d.slots.name
                           and _NAME_MARKER_RE.search(text)) else None)
            if got is not None:
                real_faq = (d.intent == "faq" and bool(d.faq_answer.strip())
                            and not _ANSWERLESS_RE.search(d.faq_answer))
                if pend == "name" or not real_faq:
                    # nothing worth speaking from the model: act as a booking
                    # turn — the flow moves to its NEXT question
                    print(f"[brain] guard pending {pend}->{got!r} "
                          f"intent={d.intent}->booking text={text[:40]!r}",
                          flush=True)
                    d.intent = "booking"
                    d.slots = SlotUpdate(
                        room_type=(got if pend == "room" else None),
                        nights=(int(got) if pend == "nights" else None),
                        name=(got if pend == "name" else None))
                else:
                    # real policy answer + an answer to our pending question
                    # in one turn: keep the answer, move the field
                    if pend == "nights":
                        self.state.nights = int(got)
                    else:
                        self.state.room_type = got
                    print(f"[brain] guard pending {pend}={got!r} (faq kept) "
                          f"text={text[:40]!r}", flush=True)
        # 3) pure yes/confirm while awaiting -> confirm, even when the model
        #    re-emits booking (flakes observed after repeated quotes)
        if (d.intent not in ("confirm", "cancel")
                and self.state.stage == "awaiting_confirm"
                and self._utter_nights(text) is None
                and self._confirm_only(text)):
            print(f"[brain] guard intent {d.intent}->confirm "
                  f"text={text[:40]!r}", flush=True)
            d.intent = "confirm"

    def answer_stream(self, user_text: str):
        """Structured path (default): validate first, then speak templates.
        AGENT_STRUCT=0 restores the legacy streaming text path."""
        if not self.structured:
            yield from super().answer_stream(user_text)
            return
        self.hangup_requested = False
        self.last_intent = None
        decision = self._generate_decision(user_text)
        self._apply_python_guards(user_text, decision)
        self.last_intent = decision.intent    # the ACTED-on intent in logs
        reply = self._compose_reply(decision, user_text)
        # Python owns termination: explicit farewell words, never a token,
        # and never leftover generated text — speak the scripted goodbye.
        # After a confirmed booking, a gratitude-only line ("धन्यवाद!",
        # "ji dhanyavad") also ends the call, regardless of what intent the
        # model chose — a post-confirm apology instead of a goodbye is the
        # worst possible last turn.
        if self._FAREWELL_RE.search(user_text or "") or (
                self.state.stage == "confirmed"
                and self._graceful_end(user_text)):
            self.hangup_requested = True
            reply = _T.get(self.language, _T["en"])["thanks"]
        reply = speech_text(collapse_repeats(reply)).strip()
        self.speakable_text = reply
        self._prev_q, self._prev_a = user_text, reply
        if reply:
            yield reply

    @staticmethod
    def _autodetect() -> str:
        try:
            tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).json()
            names = [m["name"] for m in tags.get("models", [])]
            for preferred in ("qwen2.5:7b-instruct", "qwen2.5:3b-instruct", "qwen2.5:1.7b-instruct",
                              "qwen3:1.7b", "llama3.2:3b", "mistral:instruct"):
                for n in names:
                    if n.startswith(preferred):
                        return n
            if names:
                return names[0]
        except Exception:
            pass
        return "qwen2.5:7b-instruct"

    def _generate(self, user_text: str):
        payload = {
            "model": self.model,
            # small models obey language mirroring far better when the
            # directive sits in the user turn, not only in the system prompt
            "messages": ([{"role": "system", "content": self._system_prompt()}]
                         + self.history
                         + [{"role": "user", "content":
                             user_text + ("" if self.language != "en"
                                          or os.environ.get(
                                              "AGENT_LANG_DIRECTIVE", "1")
                                          != "1" else
                                          "\n(IMPORTANT: the caller is "
                                          "speaking English. Your entire "
                                          "reply MUST be in English — do "
                                          "not use Hindi or Devanagari.)")}]),
            "stream": True,
            "keep_alive": "30m",
            "options": {"temperature": self.temperature,
                        "repeat_penalty": 1.15,
                        "num_predict": self.max_tokens,
                        "num_ctx": int(os.environ.get("AGENT_CTX", "2048"))},
        }
        _t = time.perf_counter()
        r = _SESSION.post(f"{OLLAMA_URL}/api/chat", json=payload,
                          stream=True, timeout=(3, 60))
        _t_resp = time.perf_counter() - _t
        r.raise_for_status()
        _n = 0
        for line in r.iter_lines():
            if not line:
                continue
            obj = json.loads(line)
            tok = (obj.get("message") or {}).get("content", "")
            if tok and _n == 0:
                print(f"[brain] connect={_t_resp*1000:.0f}ms "
                      f"ttft={(time.perf_counter()-_t)*1000:.0f}ms", flush=True)
            if tok:
                _n += 1
                yield tok
            if obj.get("done"):
                print(f"[brain] gen_done={(time.perf_counter()-_t)*1000:.0f}ms "
                      f"toks={_n} eval={obj.get('eval_count')} "
                      f"prompt={obj.get('prompt_eval_count')} "
                      f"eval_s={(obj.get('eval_duration') or 0) * 1e-9:.2f}",
                      flush=True)
                break


class CannedBrain(Brain):
    """Deterministic playbook Brain — for tests/scripted demos/fallbacks."""

    def __init__(self, language="hi", instructions=None):
        super().__init__(language, instructions)
        self._playbook = {
            "en": ["Hello! The quick brown fox jumped over the lazy dog near the river bank.",
                   "Sure. One moment, please.",
                   "All done! Thanks for checking in."],
            "hi": ["नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?",
                   "ठीक है। एक क्षण रुकिए।",
                   "सब हो गया। धन्यवाद।"],
        }
        self._i = 0

    def _generate(self, user_text: str):
        lines = self._playbook.get(self.language, self._playbook["en"])
        reply = lines[self._i % len(lines)]
        self._i += 1
        for word in reply.split():
            yield word + " "
