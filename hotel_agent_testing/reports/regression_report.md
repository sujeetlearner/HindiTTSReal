# Regression Report

- Before: 93/131 passed
- After: 131/131 passed
- Fixed scenarios (38): B01, B03, B08, B09, B13, B17, B18, B20, C02, C05, C10, C12, C13, E01, E06, E07, E08, E09, E10, E11, E12, E13, E20, E21, E25, E26, E27, E28, I05, I09, L01, L02, L04, L07, L08, M06, X03, X13
- Broken scenarios (0): 
- Still failing (0): 
- Cache stats: `{"active_voice_id": "builtin:Aaron Dreschner", "bytes": 274049856, "configured_voice_id": "builtin:Aaron Dreschner", "corpus_version": "1", "enabled": true, "entries": 648, "hits": 18, "languages": ["en", "hi", "hinglish"], "last_error": null, "last_evicted_entries": 0, "last_evicted_voice": null, "loaded_at": 1798208220.312544, "misses": 0, "missing_voices": [], "preload_ms": 2530.5, "voice_load_failures": 0, "voice_switches": 0}`

## Pytest
- Command: `/Users/sujeetkumarvishwakarma/coqui-tts-demo/venv/bin/python -m pytest -q tests`
- OK: True (rc=0, 11.37s)
```
........................................................................ [ 26%]
........................................................................ [ 52%]
........................................................................ [ 78%]
............................................................             [100%]
276 passed in 10.50s

```
