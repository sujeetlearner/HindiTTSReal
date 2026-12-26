# Baseline Triage

## Summary
- Total scenarios: 131
- Passed: 93
- Failed: 38
- Failure assertions: 117
- Failed by category: `{"basic_booking": 8, "missing_information": 1, "corrections": 5, "context_switching": 2, "multi_intent": 2, "edge_cases": 15, "multilingual": 5}`
- LLM advisory available: False

## Prioritized Findings

### F13 [high] multilingual_slots
- Root cause: Hindi utterance is not normalized for deterministic extraction; ordinal/number parsing can also fill the wrong pending room_type when Devanagari guest text is present.
- Affected (5): L01, L02, L04, L07, L08
- Likely files: `webapp/hotel_slots.py`, `webapp/hotel_extractor.py`, `webapp/hotel_dates.py`, `webapp/hotel_normalization.py`
- Suggested fix: Guard ordinal room selection from guest-count/devanagari tokens and normalize Hindi room/date/numeral vocabulary before extraction.
- Assertions: 23 (`{"missing_slots": 6, "slots.booking_status": 3, "slots.room_type": 2, "normalized.room_type": 2, "reply_contains.बुकिंग": 4, "pending_slots": 1, "absent_slots.room_type": 4, "absent_slots.booking_status": 1}`)
- Samples:
  - `L01`: turn[1] missing_slots: expected=[] actual=['room_type']
  - `L01`: turn[1] slots.booking_status: expected='confirmed' actual=None
  - `L01`: turn[1] slots.room_type: expected='Deluxe' actual=None
  - `L01`: turn[1] normalized.room_type: expected='Deluxe' actual=None

### F05 [high] state_consistency
- Root cause: Thanks mid-booking clears pending booking context.
- Affected (1): X03
- Likely files: `webapp/app.py`
- Suggested fix: Preserve pending booking on social acknowledgements; answer thanks and remind of missing slots.
- Assertions: 6 (`{"pending_intent": 2, "pending_slots": 2, "intent": 1, "missing_slots": 1}`)
- Samples:
  - `X03`: turn[2] pending_intent: expected='new_booking' actual=None
  - `X03`: turn[2] pending_slots: expected=['check_in_date', 'check_out_date', 'guest_count', 'room_type'] actual=[]
  - `X03`: turn[3] intent: expected='new_booking' actual='clarify_request'
  - `X03`: turn[3] missing_slots: expected=['check_in_date', 'check_out_date', 'room_type'] actual=[]

### F08 [high] slot_extraction
- Root cause: Guest-count extraction ignores children in mixed adult/child phrases.
- Affected (2): E08, E09
- Likely files: `webapp/hotel_slots.py`, `webapp/hotel_extractor.py`
- Suggested fix: Count children in total guests or explicitly clarify policy before confirming.
- Assertions: 4 (`{"slots.guest_count": 2, "normalized.guest_count": 2}`)
- Samples:
  - `E08`: turn[1] slots.guest_count: expected=3 actual=2
  - `E08`: turn[1] normalized.guest_count: expected=3 actual=2
  - `E09`: turn[1] slots.guest_count: expected=4 actual=2
  - `E09`: turn[1] normalized.guest_count: expected=4 actual=2

### F03 [high] state_consistency
- Root cause: Modification flow either routes incorrectly or mutates confirmed slot state before reference verification.
- Affected (1): C12
- Likely files: `webapp/hotel_extractor.py`, `webapp/app.py`, `webapp/hotel_response_pool.py`
- Suggested fix: Route confirmed-booking change questions to modify_reservation and defer slot mutation until verification.
- Assertions: 2 (`{"intent": 1, "sub_intent": 1}`)
- Samples:
  - `C12`: turn[2] intent: expected='modify_reservation' actual='check_in'
  - `C12`: turn[2] sub_intent: expected='booking_modification' actual='arrival_and_departure'

### F04 [high] state_consistency
- Root cause: Extend-stay request mutates check_out_date while also asking for requested_change and reference.
- Affected (1): C13
- Likely files: `webapp/hotel_extractor.py`, `webapp/app.py`
- Suggested fix: Infer requested_change from explicit extension and avoid mutating confirmed booking until verified.
- Assertions: 2 (`{"missing_slots": 1, "reply_not_contains.the change you would like": 1}`)
- Samples:
  - `C13`: turn[2] missing_slots: expected={'contains': ['reservation_reference'], 'excludes': ['requested_change']} actual=['requested_change', 'reservation_reference']
  - `C13`: turn[2] reply_not_contains.the change you would like: expected='not the change you would like' actual='I can check whether that reservation change can be made. Changes depend on the booking and availability. Please share: reservation confirmation reference, the change you would like.'

### F11 [high] state_consistency
- Root cause: Reservation-status phrasing yields a bogus reservation_reference instead of asking for a real reference.
- Affected (1): E20
- Likely files: `webapp/hotel_extractor.py`, `webapp/hotel_slots.py`, `webapp/app.py`
- Suggested fix: Do not extract generic status words as reservation_reference; require a reference-like token.
- Assertions: 1 (`{"absent_slots.reservation_reference": 1}`)
- Samples:
  - `E20`: turn[2] absent_slots.reservation_reference: expected='absent' actual={'slots': 'status', 'normalized': 'STATUS'}

### F01 [medium] slot_extraction
- Root cause: Room-type typo aliases are normalized but not matched by extractor patterns.
- Affected (15): B01, B13, B17, B18, B20, M06, C02, C05, C10, X13, I09, E06, E07, E25, E27
- Likely files: `webapp/hotel_slots.py`, `webapp/hotel_normalization.py`
- Suggested fix: Apply room alias normalization during extraction or expand typo aliases.
- Assertions: 49 (`{"reply_not_contains.december.;": 5, "slots.check_out_date": 1, "intent": 4, "reply_contains.confirmed": 4, "reply_contains.room type": 1, "reply_contains.4": 1, "sub_intent": 2, "missing_slots": 3, "pending_intent": 4, "pending_slots": 4, "slots.guest_count": 2, "slots.room_type": 4, "reply_contains.3": 1, "reply_contains.deluxe": 1, "reply_any": 1, "reply_not_contains.you’re welcome": 1, "slots.booking_status": 3, "slots.room_number": 3, "normalized.room_type": 2, "reply_contains.your booking is confirmed": 1, "reply_contains.room number": 1}`)
- Samples:
  - `B01`: turn[1] reply_not_contains.december.;: expected='not december.;' actual='Your booking is confirmed. Check-in: 26 December; check-out: 28 December.; guests: 2; room type: Deluxe; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'
  - `B13`: turn[1] reply_not_contains.december.;: expected='not december.;' actual='Your booking is confirmed. Check-in: 26th of December; check-out: 28th of December.; guests: 2; room type: Deluxe; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'
  - `B17`: turn[1] reply_not_contains.december.;: expected='not december.;' actual='Your booking is confirmed. Check-in: tomorrow; check-out: 28 December.; guests: 2; room type: Deluxe; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'
  - `B18`: turn[1] reply_not_contains.december.;: expected='not december.;' actual='Your booking is confirmed. Check-in: today; check-out: 28 December.; guests: 2; room type: Deluxe; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'

### F10 [medium] slot_extraction
- Root cause: Duration/nights phrasing is not converted into a check-out date or clarification.
- Affected (2): E12, E13
- Likely files: `webapp/hotel_dates.py`, `webapp/hotel_extractor.py`
- Suggested fix: Support duration phrases relative to check-in and preserve inferred dates.
- Assertions: 10 (`{"missing_slots": 1, "pending_intent": 1, "pending_slots": 1, "slots.booking_status": 1, "slots.room_number": 1, "normalized.check_out_date": 2, "reply_contains.confirmed": 1, "reply_contains.room number": 1, "reply_contains.29 december": 1}`)
- Samples:
  - `E12`: turn[1] missing_slots: expected=[] actual=['check_out_date']
  - `E12`: turn[1] pending_intent: expected=None actual='new_booking'
  - `E12`: turn[1] pending_slots: expected=[] actual=['check_out_date']
  - `E12`: turn[1] slots.booking_status: expected='confirmed' actual=None

### F14 [medium] multilingual
- Root cause: Hindi multilingual extraction or response selection is incomplete.
- Affected (4): L01, L02, L04, L08
- Likely files: `webapp/hotel_slots.py`, `webapp/hotel_dates.py`, `webapp/hotel_extractor.py`
- Suggested fix: Normalize Hindi terms/numbers/dates and verify language-specific reply script.
- Assertions: 7 (`{"slots.room_number": 2, "intent": 1, "sub_intent": 1, "missing_slots": 1, "normalized.check_in_date": 1, "normalized.check_out_date": 1}`)
- Samples:
  - `L01`: turn[1] slots.room_number: expected='512' actual=None
  - `L02`: turn[1] slots.room_number: expected='512' actual=None
  - `L04`: turn[5] intent: expected='new_booking' actual='room_information'
  - `L04`: turn[5] sub_intent: expected='room_booking' actual='room_information'

### F09 [medium] slot_extraction
- Root cause: Room count is missed or omitted from confirmation.
- Affected (3): E10, E11, E28
- Likely files: `webapp/hotel_slots.py`, `webapp/hotel_booking_responses.py`
- Suggested fix: Extract numeric/word room counts consistently and surface them safely in booking details.
- Assertions: 6 (`{"slots.room_count": 2, "normalized.room_count": 2, "reply_regex": 2}`)
- Samples:
  - `E10`: turn[1] slots.room_count: expected=2 actual=None
  - `E10`: turn[1] normalized.room_count: expected=2 actual=None
  - `E10`: turn[1] reply_regex: expected='(?:rooms?\\s*[:=]?\\s*2\\b|\\b2\\s+(?:deluxe\\s+)?rooms?\\b)' actual='Your booking is confirmed. Check-in: 26 December; check-out: 28 December.; guests: 4; room type: Deluxe; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'
  - `E11`: turn[1] reply_regex: expected='(?:rooms?\\s*[:=]?\\s*2\\b|\\b2\\s+(?:deluxe\\s+)?rooms?\\b)' actual='Your booking is confirmed. Check-in: 26 December; check-out: 28 December; guests: 4; room type: Deluxe; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'

### F02 [medium] response_quality
- Root cause: Punctuation/response constraints are violated by raw slot interpolation.
- Affected (3): B03, B08, B09
- Likely files: `webapp/hotel_booking_responses.py`, `webapp/hotel_extractor.py`, `webapp/hotel_dates.py`
- Suggested fix: Strip trailing sentence punctuation from extracted slot values before response templating.
- Assertions: 3 (`{"reply_not_contains.december.;": 3}`)
- Samples:
  - `B03`: turn[1] reply_not_contains.december.;: expected='not december.;' actual='Your booking is confirmed. Check-in: 27 December; check-out: 30 December.; guests: 3; room type: Suite; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'
  - `B08`: turn[1] reply_not_contains.december.;: expected='not december.;' actual='Your booking is confirmed. Check-in: 26 December; check-out: 28 December.; guests: 2; room type: Standard; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'
  - `B09`: turn[1] reply_not_contains.december.;: expected='not december.;' actual='Your booking is confirmed. Check-in: 27 December; check-out: 29 December.; guests: 2; room type: Premium; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'

### F06 [medium] intent_routing
- Root cause: Availability/room-information wording is misrouted to new_booking.
- Affected (2): I05, E26
- Likely files: `webapp/hotel_response_pool.py`, `intent/intent_classifier.py`, `webapp/app.py`
- Suggested fix: Improve trigger priority/semantic routing for room availability and room information.
- Assertions: 2 (`{"reply_not_contains.both requests": 1, "intent": 1}`)
- Samples:
  - `I05`: turn[1] reply_not_contains.both requests: expected='not both requests' actual='I can help with both requests. Got it. I have noted those details and will pass them to the team. Please confirm before I proceed with this request.'
  - `E26`: turn[1] intent: expected='room_availability' actual='new_booking'

### F07 [medium] slot_pollution
- Root cause: Fallback clarification stores date/slot data from an unrelated utterance.
- Affected (1): E01
- Likely files: `webapp/app.py`, `webapp/hotel_extractor.py`
- Suggested fix: Do not merge extracted slots on clarify_request fallback unless pending slot fill is valid.
- Assertions: 1 (`{"absent_slots.check_in_date": 1}`)
- Samples:
  - `E01`: turn[1] absent_slots.check_in_date: expected='absent' actual={'slots': 'today', 'normalized': '2026-12-25'}

### F12 [medium] booking_flow
- Root cause: Repeated identical complete booking request is confirmed again; no duplicate guard.
- Affected (1): E21
- Likely files: `webapp/app.py`
- Suggested fix: Detect already-confirmed session and return a clear duplicate/status response instead of reconfirming.
- Assertions: 1 (`{"reply_any": 1}`)
- Samples:
  - `E21`: turn[2] reply_any: expected=['already', 'existing', 'another booking', 'another room', 'duplicate'] actual='Your booking is confirmed. Check-in: 26 December; check-out: 28 December; guests: 2; room type: Deluxe; room number: 512. Thank you for calling the hotel. We look forward to welcoming you. Goodbye!'

## Source Debug Plan

- F13 `multilingual_slots` -> `webapp/hotel_slots.py:14`, `webapp/hotel_slots.py:22`, `webapp/hotel_slots.py:23`, `webapp/hotel_slots.py:26`
- F05 `state_consistency` -> `webapp/app.py:978`, `webapp/app.py:1787`, `webapp/app.py:1803`, `webapp/app.py:1804`
- F08 `slot_extraction` -> `webapp/hotel_slots.py:27`, `webapp/hotel_slots.py:69`, `webapp/hotel_slots.py:117`, `webapp/hotel_slots.py:164`
- F03 `state_consistency` -> `webapp/hotel_extractor.py:33`, `webapp/hotel_extractor.py:67`, `webapp/hotel_extractor.py:132`, `webapp/hotel_extractor.py:134`
- F04 `state_consistency` -> `webapp/hotel_extractor.py:33`, `webapp/hotel_extractor.py:67`, `webapp/hotel_extractor.py:132`, `webapp/hotel_extractor.py:134`
- F11 `state_consistency` -> `webapp/hotel_extractor.py:33`, `webapp/hotel_extractor.py:67`, `webapp/hotel_extractor.py:132`, `webapp/hotel_extractor.py:134`
- F01 `slot_extraction` -> `webapp/hotel_slots.py:27`, `webapp/hotel_slots.py:69`, `webapp/hotel_slots.py:117`, `webapp/hotel_slots.py:164`
- F10 `slot_extraction` -> `webapp/hotel_dates.py:40`, `webapp/hotel_dates.py:41`
- F14 `multilingual` -> `webapp/hotel_slots.py:14`, `webapp/hotel_slots.py:22`, `webapp/hotel_slots.py:23`, `webapp/hotel_slots.py:26`
- F09 `slot_extraction` -> `webapp/hotel_slots.py:27`, `webapp/hotel_slots.py:69`, `webapp/hotel_slots.py:117`, `webapp/hotel_slots.py:164`
- F02 `response_quality` -> `webapp/hotel_booking_responses.py:41`, `webapp/hotel_booking_responses.py:50`, `webapp/hotel_booking_responses.py:131`, `webapp/hotel_booking_responses.py:132`
- F06 `intent_routing` -> `webapp/hotel_response_pool.py:216`, `webapp/hotel_response_pool.py:231`, `webapp/hotel_response_pool.py:236`, `webapp/hotel_response_pool.py:320`
- F07 `slot_pollution` -> `webapp/app.py:1473`, `webapp/app.py:1479`, `webapp/app.py:1572`, `webapp/app.py:1840`
- F12 `booking_flow` -> `webapp/app.py:2288`, `webapp/app.py:2297`
