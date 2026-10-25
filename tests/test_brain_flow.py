# Deterministic brain/flow tests — no network, no TTS, no microphone.
# The LLM is mocked (scripted BrainDecision objects); Python logic under test:
# slot validation, booking state machine, arithmetic, hangup, schema, filters.
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import brain as B  # noqa: E402
from agent import asr as A    # noqa: E402

POLICY = ("आप रॉयल हेरिटेज होटल की फ्रंट डेस्क एजेंट रिया हैं। "
          "चेक-इन दोपहर 12 बजे, चेक-आउट सुबह 11 बजे। चेक-इन से 24 घंटे पहले "
          "तक मुफ़्त कैंसिलेशन।")


def dec(intent="booking", room=None, nights=None, name=None, faq=""):
    return B.BrainDecision(
        intent=intent,
        slots=B.SlotUpdate(room_type=room, nights=nights, name=name),
        faq_answer=faq)


class FakeBrain(B.OllamaBrain):
    """OllamaBrain with scripted decisions — exercises answer_stream for real."""

    def __init__(self, script, language="hi", instructions=POLICY,
                 rooms=None):
        super().__init__(language=language, instructions=instructions,
                         model="qwen2.5:7b-instruct", rooms=rooms)
        self._script = list(script)

    def _generate_decision(self, user_text):
        d = self._script.pop(0)
        self.last_intent = d.intent
        return d


def turn(brain, text):
    return "".join(brain.answer_stream(text))


# ---- schema contract (structured output, section 9) ------------------------

def test_flat_schema_has_no_refs_and_requires_every_key():
    sc = B._flat_schema()
    assert "$ref" not in str(sc) and "$defs" not in sc
    assert set(sc["required"]) == {"intent", "slots", "faq_answer"}
    assert set(sc["properties"]["slots"]["required"]) == {
        "room_type", "nights", "name"}
    assert sc["properties"]["intent"]["enum"][0] == "booking"


def test_invalid_decision_is_rejected_not_spoken():
    with pytest.raises(Exception):
        B.BrainDecision.model_validate_json('{"intent": "hallucinated"}')
    # and the safe fallback composes without crash
    b = FakeBrain([dec(intent="unknown")])
    assert b._compose_reply(dec(intent="unknown"), "xyz").startswith(
        B._T["hi"]["unknown"])


# ---- slot validation + omission semantics (section 7) ----------------------

def test_omitted_fields_never_erase_existing_state():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="change_booking", nights=3)])
    turn(b, "deluxe do raat naam sujeet")
    assert b.state.as_dict() == {"room_type": "deluxe", "nights": 2,
                                 "name": "सुजीत", "stage": "awaiting_confirm",
                                 "name_status": "confirmed"}
    turn(b, "nahi teen raat")
    # only the corrected field changed; room + name survived
    assert b.state.nights == 3
    assert b.state.room_type == "deluxe"
    assert b.state.name == "सुजीत"


def test_faq_and_cancel_intents_cannot_mutate_state():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="faq", room="family", nights=9,
                       faq="चेक-इन 12 बजे है।"),
                   dec(intent="cancel", nights=99)])
    turn(b, "deluxe do raat sujeet")
    turn(b, "check-in kab hota hai")
    assert b.state.room_type == "deluxe"          # faq slots ignored
    turn(b, "cancel kar do")
    assert b.state.as_dict()["room_type"] is None  # cancel resets


def test_out_of_range_nights_are_rejected():
    # bypass schema bounds to prove the Python-side guard too
    bad = B.BrainDecision.model_construct(
        intent="booking",
        slots=B.SlotUpdate.model_construct(room_type=None, nights=999,
                                           name=None),
        faq_answer="")
    worse = B.BrainDecision.model_construct(
        intent="booking",
        slots=B.SlotUpdate.model_construct(room_type=None, nights=0,
                                           name=None),
        faq_answer="")
    b = FakeBrain([bad, worse])
    turn(b, "kitni raatein")
    turn(b, "bahut saari")
    assert b.state.nights is None                  # flow will re-ask


# ---- deterministic booking flow (section 8) --------------------------------

def test_all_details_in_one_sentence_one_turn():
    b = FakeBrain([dec(room="family", nights=2, name="रमेश")])
    r = turn(b, "family suite do raat naam ramesh")
    assert b.state.stage == "awaiting_confirm"
    assert "8000" in r                              # 4000 x 2, Python math
    assert "कन्फर्म" in r


def test_flow_asks_exactly_one_missing_detail_at_a_time():
    b = FakeBrain([dec(room="deluxe"), dec(nights=2), dec(name="सुजीत")])
    r1 = turn(b, "deluxe chahiye")
    r2 = turn(b, "do raat")
    r3 = turn(b, "naam sujeet")
    assert r1 == B._T["hi"]["ask_nights"]           # room captured, next gap
    assert r2 == B._T["hi"]["ask_name"]
    assert "5000" in r3                             # quote, 2500 x 2


def test_yes_without_pending_confirmation_never_confirms():
    b = FakeBrain([dec(intent="confirm")])
    r = turn(b, "ji haan karo")
    assert b.state.stage == "idle"               # never entered the flow
    assert "कन्फर्म हो गई" not in r                 # never a confirmation
    assert r == B._T["hi"]["want_booking"]       # intent question, not room


def test_confirm_only_at_awaiting_stage_with_arithmetic():
    b = FakeBrain([dec(room="executive", nights=3, name="अनिल"),
                   dec(intent="confirm")])
    turn(b, "ek executive suite teen raat naam anil")
    r = turn(b, "ji confirm karo")
    assert b.state.stage == "confirmed"
    assert "18000" in r                             # 6000 x 3, not guessed
    assert "अनिल" in r


def test_price_question_mid_flow_keeps_the_flow():
    b = FakeBrain([dec(room="deluxe"), dec(intent="ask_price")])
    turn(b, "deluxe chahiye")
    r = turn(b, "iska price kya hai")
    assert "2500" in r                              # from verified facts
    assert B._T["hi"]["ask_nights"] in r            # booking flow continued
    assert b.state.stage == "collect"


def test_ambiguous_value_reasks_the_same_question():
    b = FakeBrain([dec(room="deluxe"), dec(nights=None)])
    turn(b, "deluxe chahiye")
    r = turn(b, "kuch din ke liye")
    assert r == B._T["hi"]["ask_nights"]            # null -> clarify, no guess


def test_cancel_with_and_without_a_pending_booking():
    b = FakeBrain([dec(intent="cancel"), dec(intent="cancel")])
    assert turn(b, "cancel") == B._T["hi"]["cancel_none"]
    b2 = FakeBrain([dec(room="deluxe", nights=1, name="x"),
                    dec(intent="cancel")])
    turn(b2, "deluxe ek raat x")
    assert turn(b2, "cancel kar do") == B._T["hi"]["cancel_pending"]
    assert b2.state.as_dict()["room_type"] is None


def test_subject_change_returns_to_flow_after_faq():
    b = FakeBrain([dec(room="deluxe", nights=2, name="रमेश"),
                   dec(intent="faq", faq="चेक-इन 12 बजे है।"),
                   dec(intent="confirm")])
    turn(b, "deluxe do raat")
    r = turn(b, "check-in ka time kya hai")
    assert "12" in r and "कन्फर्म" in r             # faq + pending q restated
    assert b.state.stage == "awaiting_confirm"      # state survived the detour
    turn(b, "ji haan")                              # now confirm works
    assert b.state.stage == "confirmed"


def test_change_after_confirmation_reopens_and_requotes():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="confirm"),
                   dec(intent="change_booking", nights=4)])
    turn(b, "deluxe do raat sujeet")
    turn(b, "ji karo")
    assert b.state.stage == "confirmed"
    r = turn(b, "do ki jagah chaar raat")
    assert b.state.nights == 4
    assert b.state.stage == "awaiting_confirm"     # re-quote, not silent
    assert "10000" in r                            # 2500 x 4 recomputed


# ---- spoken-output safety (sections 2.9 / 9) -------------------------------

def test_faq_output_is_sanitized_for_speech():
    b = FakeBrain([dec(intent="faq", faq="**चेक-इन** 12 [office] बजे है।")])
    r = turn(b, "check-in kab")
    assert "*" not in r and "[" not in r
    assert "चेक-इन" in r


def test_faq_without_answer_falls_back_to_safe_template():
    b = FakeBrain([dec(intent="faq", faq=""), dec(intent="faq", faq="   ")])
    assert turn(b, "kuch bhi").startswith(B._T["hi"]["unknown"])


def test_farewell_is_python_owned_and_scripted():
    # model returns junk FAQ for "bye" — spoken text must still be goodbye
    b = FakeBrain([dec(intent="faq", faq="बुकिंग की जानकारी चाहते हैं?")])
    r = turn(b, "bye")
    assert b.hangup_requested is True
    assert r == B._T["hi"]["thanks"]                # never the junk FAQ
    # no farewell words -> no hangup
    b2 = FakeBrain([dec(intent="faq", faq="चेक-इन 12 बजे है।")])
    r2 = turn(b2, "ok")
    assert b2.hangup_requested is False
    assert "12" in r2


def test_english_session_uses_english_templates():
    b = FakeBrain([dec(room="family", nights=2, name="Ramesh"),
                   dec(intent="confirm")], language="en")
    r1 = turn(b, "family suite for two nights, Ramesh")
    r2 = turn(b, "yes please")
    assert "Shall I confirm" in r1
    assert "confirmed" in r2 and "8000" in r2
    assert b.state.stage == "confirmed"


def test_start_session_resets_state():
    b = FakeBrain([dec(room="deluxe", nights=1, name="x")])
    turn(b, "deluxe")
    b.start_session(POLICY, "hi")
    assert b.state.as_dict()["room_type"] is None
    assert b.state.name is None and b.state.name_status == "missing"
    assert b._prev_q == "" and b.history == []


# ---- helpers (sections 2.6 / 10) -------------------------------------------

def test_expand_digits_for_hindi_speech():
    assert "पाँच हज़ार" in B.expand_digits_hi("5000 रुपये")
    assert "बारह बजे" in B.expand_digits_hi("12:00")
    assert "बीस" in B.expand_digits_hi("20")


def test_speech_text_removes_control_junk():
    out = B.speech_text("hello [HANGUP] **bold** https://x.y [note] `c`")
    assert out == "hello bold c"


def test_structured_flag_default_and_rollback():
    os.environ.pop("AGENT_STRUCT", None)
    assert B.OllamaBrain(model="qwen2.5:7b-instruct").structured is True
    os.environ["AGENT_STRUCT"] = "0"
    try:
        assert B.OllamaBrain(model="qwen2.5:7b-instruct").structured is False
    finally:
        os.environ.pop("AGENT_STRUCT", None)


# ---- STT guards (section 5A) -----------------------------------------------

def test_asr_junk_and_prompt_echo_guards():
    assert A._junk("thank you for watching")
    assert A._junk("aaaaaa")
    assert A.ASR._degenerate(A._HINDI_INIT_PROMPT)  # prompt echo rejected
    assert not A.ASR._degenerate("डीलक्स रूम चाहिए")
    assert A.ASR._canon("ur", "hi") == "hi"            # whisper ur -> hi alias
    assert A.ASR._canon("ko", "hi") == "ko"


# ---- name state + language-switch regression (STT/state bug) ---------------
# Repro: Hindi name -> Whisper mangles it -> English switch -> agent re-asks
# the name -> Hindi repeat -> mangled again -> re-asks forever. Fixes under
# test: name_status machine (missing/uncertain/confirmed), targeted
# clarification, no guessed names, state independent of history/language.

def test_hindi_name_survives_language_switch_and_faq():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="faq", faq="चेक-इन 12 बजे है।")])
    r1 = turn(b, "deluxe do raat naam sujeet")
    assert "5000" in r1
    b.language = "en"                       # caller switched mid-call
    r2 = turn(b, "what is the check-in time")
    assert b.state.name == "सुजीत"           # never cleared by the switch
    assert b.state.name_status == "confirmed"
    assert B._T["en"]["ask_name"] not in r2  # not re-asked in English
    assert "12" in r2                        # faq answered + quote restated


def test_confirmed_name_not_reeven_after_switch_back_to_hindi():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="faq", faq="Check-in is at 12 pm."),
                   dec(intent="faq", faq="ब्रेकफ़ास्ट 7 बजे से है।")])
    turn(b, "deluxe do raat sujeet")
    b.language = "en"
    turn(b, "what time is check-in")
    b.language = "hi"                        # switch back
    r = turn(b, "aur kuch batao")
    assert b.state.name == "सुजीत" and b.state.name_status == "confirmed"
    assert B._T["hi"]["ask_name"] not in r


def test_name_kept_when_next_missing_field_asked_after_switch():
    # name captured first (Hindi); room still missing; switch to English:
    # the English question must be about the ROOM, never the name again
    b = FakeBrain([dec(name="सुजीत"), dec(nights=2)])
    r1 = turn(b, "naam sujeet hai")
    assert r1 == B._T["hi"]["ask_room"]
    b.language = "en"
    r2 = turn(b, "two nights")
    assert r2 == B._T["en"]["ask_room"]      # next missing field, in English
    assert b.state.name == "सुजीत"


def test_hinglish_correction_updates_only_the_named_field():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="change_booking", name="रमेश")])
    turn(b, "deluxe do raat sujeet")
    r = turn(b, "naam ramesh hai")           # Hinglish correction
    assert b.state.name == "रमेश" and b.state.name_status == "confirmed"
    assert b.state.room_type == "deluxe" and b.state.nights == 2
    assert b.state.stage == "awaiting_confirm"
    assert "5000" in r                       # re-quote, same arithmetic


def test_unclear_name_requests_targeted_clarification_not_restart():
    # STT/LLM got nothing usable on the name turn -> "uncertain", and the
    # next question is the short clarification, not a full flow restart
    b = FakeBrain([dec(room="deluxe", nights=2),
                   dec(name=None),           # garbled transcript, no extract
                   dec(name="सुजीत")])
    turn(b, "deluxe do raat")
    r2 = turn(b, "geespe mein surid pice")   # mangled attempt
    assert r2 == B._T["hi"]["clarify_name"]
    assert b.state.name is None and b.state.name_status == "uncertain"
    r3 = turn(b, "naam sujeet hai")          # clean retry
    assert "5000" in r3
    assert b.state.name == "सुजीत" and b.state.name_status == "confirmed"


def test_never_stores_guessed_or_unusable_name():
    # model returns junk that cleans to empty -> nothing is stored, and a
    # later null keeps the name uncertain (no fabricated replacement)
    b = FakeBrain([dec(room="deluxe", nights=2),
                   dec(name="!!!"),
                   dec(name=None)])
    turn(b, "deluxe do raat")
    r2 = turn(b, "kuch aisa hi")
    assert b.state.name is None              # not stored, not guessed
    assert b.state.name_status == "uncertain"
    r3 = turn(b, "phir se")
    assert b.state.name is None
    # third consecutive name ask rotates to the alternate phrasing —
    # the agent never repeats the exact same sentence three times
    assert r3 == B._T["hi"]["clarify_name2"]


def test_word_salad_name_is_uncertain_and_blocks_quote():
    # a "name" that is obvious salad must not be quoted back as confirmed
    b = FakeBrain([dec(room="deluxe", nights=2,
                       name="सुरीद पीस पुकर्मा एक दो तीन")])
    r = turn(b, "deluxe do raat naam")
    assert b.state.name_status == "uncertain"
    assert b.state.stage == "collect"        # never reached the quote
    assert r == B._T["hi"]["clarify_name"]
    b2 = FakeBrain([dec(room="deluxe", nights=2,
                        name="सुजीत विश्वकर्मा")])
    r2 = turn(b2, "deluxe do raat naam sujeet vishwakarma")
    assert b2.state.name_status == "confirmed"   # clean 2-word name quotes
    assert b2.state.stage == "awaiting_confirm"


def test_missing_name_asked_exactly_when_required():
    b = FakeBrain([dec(room="deluxe"), dec(nights=2), dec(intent="confirm")])
    r1 = turn(b, "deluxe")
    assert r1 == B._T["hi"]["ask_nights"]    # not name yet
    r2 = turn(b, "do raat")
    assert r2 == B._T["hi"]["ask_name"]      # now, and only now
    r3 = turn(b, "ji haan")                  # yes with nothing pending
    assert B._T["hi"]["ask_name"] in r3      # still missing -> asked again


def test_state_survives_far_beyond_history_limit():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत")]
                  + [dec(intent="faq", faq="चेक-इन 12 बजे है।")] * 12)
    turn(b, "deluxe do raat sujeet")
    for _ in range(12):
        turn(b, "aur batao kuch")
    assert len(b.history) <= 8               # history truncated as designed
    assert b.state.name == "सुजीत" and b.state.name_status == "confirmed"
    assert b.state.room_type == "deluxe" and b.state.nights == 2


def test_sessions_never_share_guest_names():
    a = FakeBrain([dec(name="सुजीत")])
    c = FakeBrain([dec(intent="faq", faq="चेक-इन 12 बजे है।")])
    turn(a, "naam sujeet hai")
    turn(c, "hello")
    assert a.state.name == "सुजीत"
    assert c.state.name is None and c.state.name_status == "missing"
    c.start_session(POLICY, "hi")            # recycled brain, fresh session
    assert c.state.name is None and c.state.name_status == "missing"


# ---- ASR name-vocabulary prompt (STT side) ---------------------------------

def test_asr_prompt_carries_session_name_hints():
    assert A._prompt_for("hi", []) == A._HINDI_INIT_PROMPT
    assert A._prompt_for("en", []) == A._EN_INIT_PROMPT
    p = A._prompt_for("hi", ["Sujeet Vishwakarma"])
    assert "Sujeet Vishwakarma" in p and "डीलक्स" in p
    p_en = A._prompt_for("en", ["Sujeet", "Ramesh"])
    assert "Names: Sujeet, Ramesh" in p_en
    # hints are capped and never empty-string padded
    p6 = A._prompt_for("hi", ["a", "", "b", "c", "d", "e", "f", "g"])
    assert p6.split("नाम: ")[1] == "a, b, c, d, e, f"   # 6 max, '' dropped


def test_prompt_echo_guard_tracks_the_active_prompt():
    custom = A._prompt_for("hi", ["Sujeet Vishwakarma"])
    assert A.ASR._degenerate(custom, custom)     # echo of the *active* prompt
    assert not A.ASR._degenerate("नाम सुजीत है", custom)


# ---- two-agent battery regressions (double-question / loops) ---------------

def test_questiony_faq_yields_exactly_one_flow_question():
    # model parrots the pending question as its "answer" -> it must be
    # dropped so the turn contains ONE question, not two back to back
    b = FakeBrain([dec(intent="faq",
                       faq="कृपया बताइए कि आप किस प्रकार का कमरा चाहते हैं?"),
                   dec(intent="faq", faq="कौन सा कमरा चाहिए? कितने रात?"),
                   dec(intent="faq", faq="कृपया कौन सा कमरा चाहिए?")])
    r1 = turn(b, "haan ji")
    assert r1 == B._T["hi"]["ask_room"]
    assert r1.count("?") == 1
    r2 = turn(b, "haan ji theek hai")          # 2nd ask may repeat verbatim
    assert r2 == B._T["hi"]["ask_room"]
    r3 = turn(b, "haan ji")
    assert r3 == B._T["hi"]["ask_room2"]       # 3rd consecutive must differ
    assert r3.count("?") == 1                  # still exactly one question


def test_repeated_flow_question_rotates_after_two_identical():
    b = FakeBrain([dec(room="deluxe"), dec(nights=None), dec(nights=None),
                   dec(nights=None)])
    r1 = turn(b, "deluxe chahiye")             # nights ask #1
    r2 = turn(b, "kuch din")                   # ask #2 — same is fine
    r3 = turn(b, "kuch aur batao")             # ask #3 — must differ
    r4 = turn(b, "phir se batao")              # ask #4 — back to primary
    assert r1 == r2 == B._T["hi"]["ask_nights"]
    assert r3 == B._T["hi"]["ask_nights2"]
    assert r4 == B._T["hi"]["ask_nights"]


def test_vague_turn_while_awaiting_restates_the_quote_not_apology():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="booking")])      # vague, no slots, no question
    turn(b, "deluxe do raat sujeet")
    r = turn(b, "haan ji")                     # nothing extractable
    assert "5000" in r and "कन्फर्म" in r      # pending quote restated
    assert "माफ़ कीजिए" not in r                # never a bare apology


def test_statement_faq_answer_still_passes_through():
    b = FakeBrain([dec(intent="faq", faq="चेक-इन दोपहर 12 बजे होता है।")])
    r = turn(b, "check-in kab hai")
    assert "12" in r


# ---- post-confirm gratitude ends the call (never an apology) ---------------

def test_thanks_only_after_confirm_closes_with_scripted_goodbye():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="confirm"),
                   dec(intent="booking")])     # model MIS-classifies the thanks
    turn(b, "deluxe do raat sujeet")           # -> quote
    turn(b, "ji haan confirm karo")            # -> confirmed
    assert b.state.stage == "confirmed"
    out = []
    for tok in b.answer_stream("धन्यवाद!"):
        out.append(tok)
    assert "".join(out) == B._T["hi"]["thanks"]
    assert b.hangup_requested is True


def test_thanks_mid_flow_never_hangs_up():
    b = FakeBrain([dec(intent="faq", faq="चेक-इन दोपहर 12 बजे।")])
    list(b.answer_stream("dhanyavad"))       # stage is collect, not confirmed
    assert b.hangup_requested is False


def test_thanks_with_followup_question_does_not_hang_up():
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="faq", faq="पार्किंग निःशुल्क है।")])
    turn(b, "deluxe do raat Ramesh")         # -> awaiting_confirm
    list(b.answer_stream("thanks, parking hai kya?"))
    assert b.hangup_requested is False


# ---- python guards: utterance owns numbers, pure-yes owns confirm ----------

def test_nights_guard_utterance_wins_over_model_extraction():
    b = FakeBrain([dec(intent="booking", room="deluxe", nights=1)])
    turn(b, "deluxe do raat")
    assert b.state.nights == 2              # "do raat" beats the flake


def test_nights_guard_silent_without_spoken_count():
    b = FakeBrain([dec(intent="booking", room="deluxe", nights=1)])
    turn(b, "deluxe chahiye")
    assert b.state.nights == 1              # no number in text: untouched


def test_nights_guard_hindi_script_and_digits():
    b = FakeBrain([dec(intent="booking", room="family", nights=1),
                   dec(intent="booking", room="deluxe", nights=1)])
    turn(b, "फैमिली सूट तीन रात")
    assert b.state.nights == 3
    turn(b, "deluxe 4 raat")
    assert b.state.nights == 4


def test_confirm_guard_forces_confirm_on_booking_flake():
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="booking")])     # flake: booking, not confirm
    turn(b, "deluxe do raat Ramesh")
    r = turn(b, "ji haan confirm karo")
    assert b.state.stage == "confirmed"
    assert "5000" in r


def test_confirm_guard_never_fires_mid_flow():
    b = FakeBrain([dec(room="deluxe"), dec(intent="booking")])
    turn(b, "deluxe chahiye")
    r = turn(b, "ji haan")                    # collect stage: just an ack
    assert b.state.stage == "collect"
    assert "कन्फर्म हो गई" not in r


def test_confirm_guard_skips_when_utterance_has_new_details():
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="booking", nights=3)])
    turn(b, "deluxe do raat Ramesh")
    r = turn(b, "ji haan teen raat kar do")   # correction, not a bare yes
    assert b.state.stage == "awaiting_confirm"
    assert b.state.nights == 3
    assert "7500" in r


def test_bare_yes_after_confirm_restates_never_apologizes():
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="confirm"),
                   dec(intent="booking")])       # flake on the bare yes
    turn(b, "deluxe do raat Ramesh")
    turn(b, "ji haan confirm karo")
    assert b.state.stage == "confirmed"
    r = turn(b, "ji haan")
    assert "कन्फर्म" in r and "माफ़" not in r
    assert b.hangup_requested is False


def test_double_confirm_is_idempotent():
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="confirm"),
                   dec(intent="confirm")])        # model confirms again
    turn(b, "deluxe do raat Ramesh")
    turn(b, "ji haan")
    r = turn(b, "phir se confirm karo")
    assert "कन्फर्म हो गई" in r and "माफ़" not in r
    assert b.state.stage == "confirmed"


def test_identical_slot_echo_after_confirm_never_reopens_the_booking():
    # models echo the full slot set every turn — an identical echo is NOT a
    # modification and must not push a confirmed booking back to awaiting
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="confirm"),
                   dec(intent="booking", room="deluxe", nights=2,
                       name="Ramesh")])
    turn(b, "deluxe do raat Ramesh")
    turn(b, "ji haan")
    assert b.state.stage == "confirmed"
    list(b.answer_stream("dhanyavad"))         # echo + thanks on one turn
    assert b.state.stage == "confirmed"        # still confirmed...
    assert b.hangup_requested is True          # ...and the thanks gate fired


def test_real_post_confirm_change_still_reopens():
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="confirm"),
                   dec(intent="change_booking", nights=4)])
    turn(b, "deluxe do raat Ramesh")
    turn(b, "ji haan")
    r = turn(b, "do ki jagah chaar raat")
    assert b.state.stage == "awaiting_confirm"     # real change reopens
    assert "10000" in r


def test_content_carrying_thanks_after_confirm_still_closes():
    # observed live: 'धन्यवाद, आपका सहयोग...' (garbled caller line) got a faq
    # answer in the wrong language -> engine fallback — gratitude must win
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="confirm"),
                   dec(intent="faq", faq="You are welcome.")])
    turn(b, "deluxe do raat Ramesh")
    turn(b, "ji haan")
    out = "".join(b.answer_stream("धन्यवाद, आपका सहयोग"))
    assert out == B._T["hi"]["thanks"]
    assert b.hangup_requested is True


def test_thanks_with_new_question_after_confirm_never_closes():
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="confirm"),
                   dec(intent="ask_price")])
    turn(b, "deluxe do raat Ramesh")
    turn(b, "ji haan")
    list(b.answer_stream("dhanyavad, parking kitne ka hai?"))
    assert b.hangup_requested is False


def test_repeated_confirm_acks_never_echo_verbatim_three_times():
    b = FakeBrain([dec(room="deluxe", nights=2, name="Ramesh"),
                   dec(intent="confirm"),
                   dec(intent="booking", room="deluxe", nights=2,
                       name="Ramesh"),
                   dec(intent="confirm"),
                   dec(intent="confirm")])
    turn(b, "deluxe do raat Ramesh")
    r1 = turn(b, "ji haan")
    r2 = turn(b, "ji haan confirm karo")      # restatement 1
    r3 = turn(b, "haan ji")                   # restatement 2
    r4 = turn(b, "ok")                        # restatement 3
    assert "कन्फर्म हो गई" in r1
    seq = [r1, r2, r3, r4]
    for i in range(len(seq) - 2):              # never 3 identical in a row
        assert len({seq[i], seq[i + 1], seq[i + 2]}) > 1, seq[i:i + 3]
    assert b.state.stage == "confirmed"


# ---- idle entry + pending-question ownership (double-question brief) --------

def test_greeting_alone_is_one_response_never_the_flow_question():
    # CASE A: fresh "Hello" -> greeting ONLY — never greeting + ask_room
    b = FakeBrain([dec(intent="greeting")])
    r = turn(b, "hello")
    assert r == B._T["hi"]["greeting"]
    assert r.count("?") == 1
    assert b.state.stage == "idle"


def test_greeting_mid_flow_never_chains_or_advances():
    b = FakeBrain([dec(room="deluxe"), dec(intent="greeting")])
    turn(b, "deluxe chahiye")                  # flow waiting on nights
    r = turn(b, "namaste")
    assert r == B._T["hi"]["greeting"]         # no ask_nights appended
    assert b.state.stage == "collect"          # state untouched by the greet
    assert b.state.nights is None


def test_fresh_vague_booking_asks_intent_not_room():
    b = FakeBrain([dec(intent="booking")])
    r = turn(b, "haan ji")
    assert r == B._T["hi"]["want_booking"]
    assert b.state.stage == "idle"
    assert r.count("?") == 1


def test_second_vague_turn_enters_the_flow_no_want_booking_loop():
    b = FakeBrain([dec(intent="booking"), dec(intent="booking")])
    assert turn(b, "haan ji") == B._T["hi"]["want_booking"]
    r = turn(b, "hello")                       # still vague -> engage anyway
    assert b.state.stage == "collect"
    assert r == B._T["hi"]["ask_room"]


def test_unknown_at_fresh_session_is_an_apology_alone():
    b = FakeBrain([dec(intent="unknown")])
    r = turn(b, "blah blah xyz")
    assert r == B._T["hi"]["unknown"]          # never an unsolicited room ask
    assert b.state.stage == "idle"


def test_booking_entry_content_at_fresh_session_starts_the_flow():
    b = FakeBrain([dec(intent="booking")])     # model flaked: null slots
    r = turn(b, "book karna hai")
    assert b.state.stage == "collect"
    assert r == B._T["hi"]["ask_room"]


def test_pending_nights_answer_under_faq_intent_advances_once():
    # CASE B: we asked for nights; the answer came back as faq — the nights
    # question must never repeat; the turn moves to the NAME
    b = FakeBrain([dec(room="deluxe"),
                   dec(intent="faq", faq="ब्रेकफ़ास्ट सुबह 7 बजे से है।")])
    assert turn(b, "deluxe chahiye") == B._T["hi"]["ask_nights"]
    r = turn(b, "do raat rukna hai")
    assert b.state.nights == 2                 # utterance owns the count
    assert B._T["hi"]["ask_name"] in r         # next field is asked...
    assert B._T["hi"]["ask_nights"] not in r   # ...and nights is never repeated


def test_pending_room_answer_under_unknown_intent_advances_once():
    b = FakeBrain([dec(intent="booking"), dec(intent="unknown")])
    assert turn(b, "booking karni hai") == B._T["hi"]["ask_room"]
    r = turn(b, "deluxe chahiye")              # room word, model said unknown
    assert b.state.room_type == "deluxe"
    assert r == B._T["hi"]["ask_nights"]


def test_pending_name_answer_under_faq_intent_captures_name():
    b = FakeBrain([dec(room="deluxe", nights=2),
                   dec(intent="faq", faq="रद्दीकरण मुफ़्त है।",
                       name="सुजीत")])           # model extracted + misread
    assert turn(b, "deluxe do raat") == B._T["hi"]["ask_name"]
    r = turn(b, "naam sujeet hai")
    assert b.state.name == "सुजीत"
    assert b.state.name_status == "confirmed"
    assert "5000" in r and "कन्फर्म" in r       # straight to the quote


def test_faq_answer_and_pending_nights_in_one_turn_keeps_the_answer():
    # a REAL policy answer + an answer to our pending question: both spoken,
    # field moved, flow asks for the next one
    b = FakeBrain([dec(room="deluxe"),
                   dec(intent="faq", faq="चेक-इन दोपहर 12 बजे है।")])
    turn(b, "deluxe chahiye")                  # -> ask_nights
    r = turn(b, "do raat, check-in kya time hai?")
    assert b.state.nights == 2
    assert "12" in r                           # the faq answer survives
    assert B._T["hi"]["ask_name"] in r         # and the NEXT question


def test_faq_turn_without_pending_answer_never_mutates():
    # no pending field (form complete) -> faq slots stay ignored
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="faq", faq="चेक-इन 12 बजे है।",
                       room="family", nights=9)])
    turn(b, "deluxe do raat sujeet")           # -> awaiting_confirm
    turn(b, "check-in kab hota hai")
    assert b.state.room_type == "deluxe" and b.state.nights == 2
    assert b.state.stage == "awaiting_confirm"


def test_room_outside_the_hotels_list_never_stored():
    d = B.BrainDecision.model_construct(
        intent="booking",
        slots=B.SlotUpdate.model_construct(room_type="presidential",
                                           nights=None, name=None),
        faq_answer="")
    b = FakeBrain([d])
    r = turn(b, "presidential suite chahiye")
    assert b.state.room_type is None           # unknown id -> never stored
    assert r == B._T["hi"]["ask_room"]


def test_language_switch_after_idle_entry_preserves_everything():
    b = FakeBrain([dec(room="deluxe", nights=2, name="सुजीत"),
                   dec(intent="faq", faq="Check-in is at 12 pm.")])
    turn(b, "deluxe do raat sujeet")
    b.language = "en"
    r = turn(b, "what is the check-in time")
    assert b.state.name == "सुजीत" and b.state.stage == "awaiting_confirm"
    assert B._T["en"]["ask_name"] not in r
    assert "12" in r
