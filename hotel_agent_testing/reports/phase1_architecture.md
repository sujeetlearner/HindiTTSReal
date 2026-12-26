# Phase 1 — Architecture Map

## Runtime surfaces
- `webapp/app.py` is the Flask application. Importing it loads Coqui XTTS v2 on MPS, warms the model, preloads the pre-rendered speech cache, and warms the intent classifier/semantic index unless disabled by env flags.
- Two blueprints are registered at the bottom of `app.py`:
  - `agent_bp` (`webapp/agent_api.py`) — older voice-agent flow with Whisper ASR and streaming TTS.
  - `rule_agent_bp` (`webapp/rule_agent_api.py`) — hotel rule-agent session API. This is the actual receptionist interface under test.
- Rule-agent UI: `GET /hotel-agent` (`webapp/templates/rule_agent.html`).
- Session API:
  - `POST /hotel-agent/session/start` creates an in-memory session and calls the engine with `"hello"`.
  - `POST /hotel-agent/session/<sid>/say` loads session state/history, calls the engine, and persists the returned state/history in `rule_agent_api._SESSIONS`.
  - `DELETE|POST /hotel-agent/session/<sid>` ends a session.
  - `GET /hotel-agent/config`, `/hotel-agent/debug/log`, `/cache/prerendered/stats`, `/speech/<key>.pcm`, `/speech/compose`, `/stream`.

## Core per-turn pipeline
`RuleBasedApproachForResponseGeneration()` (`webapp/app.py:1105`) wraps `_rule_based_response_generation_impl()` and owns trace start/end.

Inside `_rule_based_response_generation_impl()`:
1. Normalize utterance and resolve language (`en`, `hi`, `hinglish`; only `auto` if passed directly, while the session API normalizes `auto` to `en`).
2. Preliminary slot extraction: `extract_hotel_slots_hybrid()` combines deterministic extraction (`hotel_extractor.py` + `hotel_dates.py` + `hotel_slots.py`) with optional Ollama LLM extraction (`hotel_llm_extractor.py`) under `HOTEL_EXTRACTION_MODE` (default `auto`). Deterministic results win conflicts; ungrounded LLM guest counts are rejected.
3. Intent matching via nested `HotelReceptionistBrainEngine`:
   - exact trigger phrase (longest normalized match),
   - negation handling inside a 4-token window before/after trigger,
   - trained classifier (`intent/hotel_intent_classifier.joblib` via `intent/intent_classifier.py`),
   - multilingual semantic similarity fallback (`_SemanticIntentIndex`, `paraphrase-multilingual-MiniLM-L12-v2`, threshold 0.60, margin 0.04).
4. Multi-intent path (`intent/hotel_multi_intent.py`): marker detection (`and`, punctuation, `also`, etc.), clause splitting, deterministic task extraction, optional Ollama extraction, per-task slot filling, dependency propagation, emergency deferral, negation, task continuation. The path is rejected when pending booking state must be preserved or booking details accompany a room question.
5. Single-intent path: pending-slot answer override, negation handling, pending follow-up preservation (informational interruptions while a booking is pending), booking-context restoration/inference, and clarify fallback.
6. Merge slots from prior state + new extraction; normalized slots are updated from the extractor. If check-in changes while raw check-out is relative (`5 days later`), app recomputes normalized check-out from normalized check-in and emits `booking.relative_checkout_recomputed`.
7. Response selection:
   - `new_booking` with all required slots present -> inject room number `512`, set `booking_status="confirmed"`, build confirmation segments, `should_hangup=True`.
   - `new_booking` with missing slots -> progress + missing prompt + room choices.
   - Informational follow-up with preserved pending booking -> answer then append booking reminder.
   - Other intents with missing required slots -> response text + missing-slot suffix.
   - Other backend intents with all slots -> generic completion acknowledgment.
   - No match -> clarify fallback.
8. State update: `slots`, `normalized_slots`, `current_intent`, `pending_intent`, `pending_slots`, `room_options_offered`, `language`, `turn_number`, `history_turns`; multi-intent also maintains `tasks` and `active_task_id`.
9. Speech metadata (`_speech_metadata`) computes a cache key from text + voice + TTS language, checks the in-memory pre-rendered cache, marks prebuilt status, and builds per-segment metadata + `/speech/compose` URL. It does not synthesize audio during text turns.

## Booking data model discovered in source
- Actual `new_booking` required slots (`webapp/hotel_response_pool.py`):
  - `check_in_date`
  - `check_out_date`
  - `guest_count`
  - `room_type`
- Supported extra extracted slots: `room_count`, `room_number`, `reservation_reference`, `callback_time`, `issue`, `requested_change`.
- Normalization: `guest_count` 1–50; `room_count` 1–20; room types Standard/Deluxe/Premium/Suite/Family (plus extended input aliases); ISO dates; `check_out_date` must be after `check_in_date`.
- There is **no booking database, persistence layer, unique booking ID, price engine, availability inventory, customer name, or contact field** in the rule-agent flow. Confirmation is session-state only.
- `room_count` is extracted but not required, not merged into confirmation text, and not validated as part of booking confirmation.

## Extraction details
- Dates (`hotel_dates.py`): relative (`today`, `tomorrow`, `5 days later`), weekdays, month/day, numeric and ISO formats, labeled check-in/check-out roles; invalid pairs are removed from merged slots with validation errors.
- Slots (`hotel_slots.py`): guest count patterns (English/Hinglish numeric words and qualifiers), room type aliases, room option questions, no-preference detection, ordinal room choice.
- Normalization (`hotel_normalization.py`): India timezone reference date, ISO conversion, relative checkout resolution, room aliases, value bounds, date-pair validation.
- Hybrid LLM (`hotel_hybrid_extractor.py`): skips calls for generic booking requests, deterministic pending resolution, no booking signal, informational questions, etc.; rejects LLM fields marked uncertain or guest count without lexical evidence; handles cooldown after transport errors.

## Response/voice details
- Answer pool: 37 intents in `webapp/hotel_response_pool.py` with triggers, multilingual responses, required slots, next action, backend/human flags.
- Booking phrasing lives in `webapp/hotel_booking_responses.py` (progress prefix + dynamic details + missing prompt/room options; confirmation intro + dynamic details + cached closing).
- Speech pre-rendering corpus: `webapp/speech_corpus.py` enumerates all static speakable phrases; `scripts/build_speech_cache.py` stores normalized text PCM in MongoDB/GridFS.
- `webapp/prerendered_speech.py` loads one active voice into RAM (`_RUNTIME_CACHE`); runtime lookup is by `speech_cache_key(text, voice_id, tts_language)`. `SpeechCache.stats` reports entries/hits/misses.
- `/speech/compose` joins prebuilt cached segments and live-synthesizes missing segments, returning raw `audio/pcm` after all segments are assembled (`X-Cache: PRELOADED|MIXED`).
- `/stream` provides chunked live synthesis for fallback.

## Debug/observability
- `webapp/rule_debug.py` uses a `ContextVar` trace with 8-char trace ID, JSON lines prefixed by timestamp + `[RULE-DEBUG]`, written to `logs/rule_agent_debug.log` and stdout. Stages include `rule_engine.*`, `slots.*`, `intent.*`, `multi.*`, `response.selection`, `speech.metadata.*`, `api.session.*`.

## Known architectural limitations relevant to QA
- Sessions are in-process memory only (max 200, 6h TTL), not shared across workers/restarts.
- No persisted reservation or duplicate-booking prevention; repeated “confirm” can only mutate session state.
- No name/contact collection; room count is informational only and absent from confirmation; prices/availability are explicitly deferred to backend and never returned as concrete values.
- The rule-agent API has no audio upload/STT endpoint; STT for it is browser `SpeechRecognition` in `rule_agent.html`. Server-side Whisper belongs to the separate `/agent` flow and is not exercised by text session tests.
- Mixed speech replies perform live synthesis inside `/speech/compose` and buffer the full response before returning.
