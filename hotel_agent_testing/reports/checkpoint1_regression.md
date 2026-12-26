# Regression Report

- Before: 93/131 passed
- After: 130/131 passed
- Fixed scenarios (38): B01, B03, B08, B09, B13, B17, B18, B20, C02, C05, C10, C12, C13, E01, E06, E07, E08, E09, E10, E11, E12, E13, E20, E21, E25, E26, E27, E28, I05, I09, L01, L02, L04, L07, L08, M06, X03, X13
- Broken scenarios (1): C15
- Still failing (0): 
- Cache stats: `{"active_voice_id": "builtin:Aaron Dreschner", "bytes": 274049856, "configured_voice_id": "builtin:Aaron Dreschner", "corpus_version": "1", "enabled": true, "entries": 648, "hits": 18, "languages": ["en", "hi", "hinglish"], "last_error": null, "last_evicted_entries": 0, "last_evicted_voice": null, "loaded_at": 1798208021.896644, "misses": 0, "missing_voices": [], "preload_ms": 2189.4, "voice_load_failures": 0, "voice_switches": 0}`

## Pytest
- Command: `/Users/sujeetkumarvishwakarma/coqui-tts-demo/venv/bin/python -m pytest -q`
- OK: False (rc=2, 6.79s)
```
ERROR TTS/tests/tts_tests2/test_fast_pitch_speaker_emb_train.py
ERROR TTS/tests/tts_tests2/test_fast_pitch_train.py
ERROR TTS/tests/tts_tests2/test_fastspeech_2_speaker_emb_train.py
ERROR TTS/tests/tts_tests2/test_fastspeech_2_train.py
ERROR TTS/tests/tts_tests2/test_feed_forward_layers.py
ERROR TTS/tests/tts_tests2/test_forward_tts.py
ERROR TTS/tests/tts_tests2/test_glow_tts.py
ERROR TTS/tests/tts_tests2/test_glow_tts_d-vectors_train.py
ERROR TTS/tests/tts_tests2/test_glow_tts_speaker_emb_train.py
ERROR TTS/tests/tts_tests2/test_glow_tts_train.py
ERROR TTS/tests/vc_tests/test_freevc.py
ERROR TTS/tests/vocoder_tests/test_fullband_melgan_train.py
ERROR TTS/tests/vocoder_tests/test_hifigan_train.py
ERROR TTS/tests/vocoder_tests/test_melgan_train.py
ERROR TTS/tests/vocoder_tests/test_multiband_melgan_train.py
ERROR TTS/tests/vocoder_tests/test_parallel_wavegan_train.py
ERROR TTS/tests/vocoder_tests/test_vocoder_gan_datasets.py
ERROR TTS/tests/vocoder_tests/test_vocoder_losses.py
ERROR TTS/tests/vocoder_tests/test_vocoder_melgan_discriminator.py
ERROR TTS/tests/vocoder_tests/test_vocoder_melgan_generator.py
ERROR TTS/tests/vocoder_tests/test_vocoder_parallel_wavegan_discriminator.py
ERROR TTS/tests/vocoder_tests/test_vocoder_parallel_wavegan_generator.py
ERROR TTS/tests/vocoder_tests/test_vocoder_pqmf.py
ERROR TTS/tests/vocoder_tests/test_vocoder_rwd.py
ERROR TTS/tests/vocoder_tests/test_vocoder_wavernn.py
ERROR TTS/tests/vocoder_tests/test_vocoder_wavernn_datasets.py
ERROR TTS/tests/vocoder_tests/test_wavegrad.py
ERROR TTS/tests/vocoder_tests/test_wavegrad_layers.py
ERROR TTS/tests/vocoder_tests/test_wavegrad_train.py
ERROR TTS/tests/vocoder_tests/test_wavernn_train.py
ERROR TTS/tests/xtts_tests/test_xtts_gpt_train.py
ERROR TTS/tests/xtts_tests/test_xtts_v2-0_gpt_train.py
ERROR TTS/tests/zoo_tests/test_models.py
ERROR test_en.py
ERROR test_hi_clone.py
ERROR test_xtts.py
!!!!!!!!!!!!!!!!!!! Interrupted: 86 errors during collection !!!!!!!!!!!!!!!!!!!
86 errors in 5.72s

```
