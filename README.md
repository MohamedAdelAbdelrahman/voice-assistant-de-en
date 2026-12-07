# Real-time Voice Assistant (DE + EN)

[![tests](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/actions/workflows/tests.yml/badge.svg)](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/actions/workflows/tests.yml)

A voice assistant for the shop floor. Ask in German or English ("Wie ist der Status von Linie 2?", "Create a maintenance ticket for machine 7.") and get a spoken answer in the same language. Response time is measured and optimized one stage at a time.

```
Silero VAD → faster-whisper (STT + language ID) → local LLM (Ollama) + function calling ─┬─ get_line_status / list_alarms / create_ticket
                                                                                         ├─ get_machine_telemetry (AI4I 2020 data)
                                                                                         └─ ask_manual (maintenance handbook search)
                                                  → sentence streaming → Piper TTS
```

> 🚧 Work in progress. See [ROADMAP.md](ROADMAP.md) for the day-by-day plan and current status.

## Quickstart

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# optional: synthetic smoke-test WAVs (Windows built-in voices)
powershell -ExecutionPolicy Bypass -File scripts/make_synthetic_samples.ps1

python scripts/transcribe_files.py eval/samples   # VAD -> STT, per-stage timings in results/latency_raw.jsonl

# full text pipeline: VAD -> STT -> LLM + tools -> answer
ollama pull qwen2.5:3b                              # local LLM, free (https://ollama.com)
python scripts/run_file.py eval/samples
python scripts/run_file.py eval/samples --llm claude   # optional: Claude API, key in .env
python scripts/run_file.py eval/samples --tts-out results/answers   # also speak the answers, sentence by sentence (Piper, voices download on first use)
python scripts/compare_streaming.py eval/samples   # first audio with vs. without streaming -> results/streaming.md
python scripts/fetch_datasets.py                  # free eval datasets (FLEURS, AI4I 2020), see DATASETS.md
pytest

# live push-to-talk app in the browser (microphone)
python -m server.app                               # loads + warms up all models, then http://127.0.0.1:8000
python scripts/live_client.py eval/samples/*.wav   # or drive it with WAV files instead of the microphone
```

## Live push-to-talk app

`python -m server.app` loads Silero VAD, faster-whisper, both Piper voices and the LLM once, warms them up, and then serves one page at http://127.0.0.1:8000. Hold the button (or Space) and speak German or English. The answer is spoken sentence by sentence as the LLM writes it, and talking again interrupts it. FastAPI + one WebSocket: the browser sends 16 kHz PCM when the button is released, and the server streams back the transcript, tool calls, answer text and one WAV per sentence. There is a text box for use without a microphone, and the last turn's timings are shown next to the chat.

**Confirmation before actions.** The assistant never creates a ticket on its own. When the LLM asks for `create_ticket`, the turn ends and the app reads the ticket back with a fixed sentence: *"Soll ich das Ticket anlegen? Maschine 7, Priorität hoch: die Spindel ist überheizt."* Only an explicit "ja" or "yes" (spoken or as a button) creates it, and "nein", "cancel" or a new question drops it. The yes/no step needs no LLM call, and the user hears speech recognition errors in the description before anything is saved.

**Interpreter mode** (switch at the top): German speech comes out as spoken English and the other way round. This is a first version; the glossary and quality evaluation follow on Day 11.

Latency from button release to the first spoken word: p50 5.1 s, p95 6.5 s on 40 recordings ([results/live.md](results/live.md)). Push-to-talk saves the 1 s end-of-speech wait of the hands-free pipeline. The 2 s target is not reached yet: STT (~3 s on CPU) and the LLM tool round (~2 s) are the remaining large parts.

## Maintenance handbook (`ask_manual`)

How-to and safety questions ("Was bedeutet E-204?", "What do I have to do before I open a machine?") are answered from a short fictional DE/EN handbook in `functions/data/manual/`, one section per alarm code or procedure. `functions/manual.py` searches it with BM25: no extra model, under 1 ms per query, and it copes with STT spellings of alarm codes ("E 204", "E204") and German compounds. Answers name their handbook section.

qwen2.5:3b often answered safety questions from general knowledge instead of calling the tool, even with explicit prompt rules (7/10 correct on a text check). The Ollama backend therefore runs the handbook search up front when the question is clearly a how-to or safety question. This brought the check to 10/10 and saves one LLM round trip.

## Sentence-level streaming

The answer is spoken while the LLM is still writing it. `pipeline/sentences.py` splits the token stream into sentences without breaking abbreviations, decimals or dates ("z. B.", "Nr. 7", "3.5 bar", "am 3. Dezember"). `pipeline/streaming.py` hands each finished sentence through a queue to a Piper worker thread. On 5 sample files this brought the median time from transcript to first audio down from 3.3 s to 1.3 s ([results/streaming.md](results/streaming.md)).

## Licences

Code dependencies include Piper TTS (`piper-tts`, GPL-3.0), used unmodified. The voices are `de_DE-thorsten-medium` (CC0) and `en_US-ljspeech-medium` (public domain); datasets and their licences are listed in [DATASETS.md](DATASETS.md).

## Repo structure

```
pipeline/   vad, stt, llm, tts, sentence streaming + latency timing
functions/  callable tools + mock shop-floor data + maintenance manual
server/     live push-to-talk app (FastAPI + WebSocket, one static page)
eval/       test recordings, WER + latency scripts
results/    latency tables and charts
scripts/    CLI entry points
```
