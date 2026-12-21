# Roadmap: Real-time Voice Assistant (DE + EN)

A voice assistant for industrial companies. Ask a question in German or English and get a spoken answer back fast. It answers from the company's own data and documents, can act as a DE↔EN interpreter, and gives clearly marked general answers to questions outside the company data. A new company is set up with a config file and a folder of documents, without code changes. Response time is measured and optimized one stage at a time.

**Pipeline:** Silero VAD → faster-whisper (STT + language detection) → LLM with function calling (`get_line_status`, `create_ticket`, `list_alarms`, `get_machine_telemetry`, and `ask_knowledge` over the company's documents) → Piper TTS, with sentence-level streaming

**Modes:** assistant (company data + documents, general chat as a marked fallback) · interpreter (DE↔EN, speech to speech)

**Time budget:** 12 working days · ~3 h/day · ~36 h total (extended from 10 days on 2026-11-29 for the company knowledge base, interpreter mode and general chat)
**Timeline:** Wed 2026-11-25 → Thu 2026-12-10
**Target:** first audio within **2.0 s (p95)** after the speaker stops talking, on CPU

Legend: ✅ done · 🔄 in progress · ⬜ not started

---

## Milestones

| Milestone | Date | Done when |
|---|---|---|
| **M1: Offline pipeline** | Fri 2026-11-27 (Day 3) | A WAV file goes in, the right function is called, and a text answer comes out in the same language |
| **M2: Spoken + streaming** | Tue 2026-12-01 (Day 5) | A WAV file goes in and spoken audio comes out, starting on the first sentence. Tag `v0.1` |
| **M3: Evaluated** | Thu 2026-12-03 (Day 7) | Baseline WER, function-call accuracy and latency p50/p95 are in `results/` |
| **M4: Optimized + live** | Mon 2026-12-07 (Day 9) | Before/after latency table is filled in and push-to-talk works from the microphone |
| **M5: Company-ready** | Wed 2026-12-09 (Day 11) | A second example company runs from its own config and documents without code changes; interpreter mode and general chat work and are evaluated |
| **M6: Release** | Thu 2026-12-10 (Day 12) | README, charts and demo video are done. Tag `v1.0` |

---

## Week 1: Build the pipeline on recorded audio

### Day 1 · Wed 2026-11-25 · Setup + STT on files (3 h) ✅
- [x] Repo skeleton: `pipeline/`, `functions/`, `server/`, `eval/`, `results/`, `pyproject.toml` / `requirements.txt`, `.gitignore`
- [x] Record or collect 5–10 sample WAVs (16 kHz mono), both DE and EN
- [x] `pipeline/stt.py`: load faster-whisper **once** at startup, warm it up, transcribe a file, return the text and the detected language
- [x] `pipeline/timing.py`: a small `Timer` context manager that writes one JSONL record per stage
- **Commit:** `feat: project skeleton + faster-whisper STT with language detection`
- **Note:** first measurement with `small` int8 on CPU: STT takes about 4–6 s per short utterance. That alone is over the 2 s target, so STT is the first thing to optimize on Day 8.

### Day 2 · Thu 2026-11-26 · VAD + tools (3 h) ✅
- [x] `pipeline/vad.py`: use Silero VAD to trim leading and trailing silence and detect when speech ends
- [x] Chain VAD → STT on files and log both timings
- [x] `functions/`: mock shop-floor data (lines 1–5, machines 1–12, alarms, tickets) as JSON
- [x] Implement `get_line_status(line_id)`, `list_alarms(line_id?, severity?)`, `create_ticket(machine_id, description, priority)` with JSON schemas
- [x] Unit tests for the tools
- **Commit:** `feat: Silero VAD + shop-floor tools with schemas`
- **Note:** Silero v6 runs via onnxruntime using the model bundled with faster-whisper, so there is no torch dependency. VAD takes about 10–20 ms per utterance. End of speech is detected `silence_ms` (default 500 ms) after the last speech frame. That wait counts directly toward the 2 s budget, so it gets tuned on Day 8. Trimming silence barely changes STT time because Whisper pads every input to a 30 s window.

### Day 3 · Fri 2026-11-27 · LLM function calling (3 h) ✅ → **M1 reached**
- [x] `pipeline/llm.py`: LLM client (Ollama or API) with tool calling and a streaming response
- [x] System prompt: answer in the detected language, keep answers short and easy to speak
- [x] Tool loop: the LLM calls a tool, gets the result, and writes the final answer
- [x] `scripts/run_file.py`: takes a WAV and prints the transcript, the tool call and the answer
- **Commit:** `feat: LLM function calling, end-to-end text pipeline on audio files`
- **Decision:** the LLM runs **locally via Ollama** (free, offline) on the laptop GPU (GTX 1650, 4 GB). The Claude API backend is kept as an option (`--llm claude`) for a later cloud-vs-local comparison.
- **Model choice** (6 DE/EN questions, text only):

  | Model | Correct tool | Runs on | Notes |
  |---|---|---|---|
  | **qwen2.5:3b** | **6/6** | 100% GPU | chosen; 2.5–5.4 s per turn |
  | qwen3:4b-instruct | 1/6 | 68% GPU | answered from imagination instead of calling tools |
  | qwen3:4b | n/a | 66% GPU | writes its reasoning into the answer despite `think=False`, ~6 min per turn |

- **Open issues for Day 5 and Day 8:**
  - Answers are sometimes too long or use list formatting, which doesn't work for speech.
  - One arithmetic slip (52 out of a target of 50 was called "92%").
  - When the user gave no description, the model invented one for a ticket. The Day 9 confirmation step guards against this.
  - First LLM token takes 1.7–3.5 s because the tool round runs before any text. STT (~3.8 s) is still the largest stage.

### Day 4 · Mon 2026-11-30 · Maintenance manual Q&A + TTS (3 h) ✅
- [x] `functions/data/manual/`: a short DE/EN maintenance handbook: what each alarm code means, the fix steps, safety rules (e.g. lockout before opening a machine)
- [x] `functions/manual.py`: an `ask_manual(question)` tool that finds the most relevant handbook sections with local keyword/BM25 search (free, no extra model) and returns them with their source
- [x] Routing rules in the prompt: status/alarms/tickets go to the direct tools; "how do I…", "what does E-204 mean", safety questions go to `ask_manual`; the answer cites only the handbook
- [x] `pipeline/tts.py`: Piper with one German voice (`de_DE-thorsten`, CC0) and one English voice (check the licence first: `en_US-lessac` is reported as non-commercial), loaded once, voice chosen by language
- [x] CI: GitHub Actions workflow runs `pytest` on every push, with a "tests passing" badge in the README (the tests use fakes, so no models or GPU are needed)
- **Commit:** `feat: maintenance manual Q&A tool + Piper TTS (DE/EN)`
- **Change:** this replaces the earlier plan to bridge to a separate "Project B" LangGraph agent, which doesn't exist.
- **Note:** done on Sat 2026-11-28, ahead of the calendar date.
- **Handbook:** 12 sections (8 alarm codes, LOTO, protective equipment, tool change, who to call), the same IDs in DE and EN. The BM25 search handles STT spellings of codes ("E 204", "E204") and German compounds ("Spindelüberhitzung"), and finds the right section for all 11 test questions in `tests/test_manual.py`.
- **Routing:** with the routing rules in the prompt alone, qwen2.5:3b called the right tool for 7 of 10 text questions. It answered lockout, emergency-stop and injury questions from general knowledge. Two fixes brought it to 10/10:
  - The Ollama backend now runs `ask_manual` before the LLM when the question is clearly a how-to or safety question. A regex catches phrasing like "how do I", "was bedeutet" or "bevor ich". This also saves one LLM round, so the first token comes after ~1.5–1.8 s instead of ~2–3 s.
  - The new prompt block made English answers about line status come out in German. The block is now placed after the answer rules, and the reply language is repeated after every tool result.
- **TTS:** English voice: `en_US-ljspeech-medium` (LJ Speech, public domain). Lessac's model card doesn't state its licence, so it isn't used. Loading takes ~0.8 s per voice. The first synthesis takes ~3.5 s, so both voices are warmed up at startup. After that, Piper synthesizes 9–24 s of audio in 0.4–1.1 s. `run_file.py --tts-out` speaks the whole answer at once; Day 5 streams it sentence by sentence.
- **Open issues for Day 5 and Day 8:**
  - Answers are still too long for speech: up to 24 s of audio, with lists for alarms. For manual questions, the model sometimes reads the whole handbook section out instead of the two or three main steps.
  - STT is still the largest stage at ~5.5 s.
  - The model still invents a ticket description when the user gives none (en_02). The Day 9 confirmation step guards against this.

### Day 5 · Tue 2026-12-01 · Streaming (3 h) ✅ → **M2 reached**
- [x] Split the LLM token stream into sentences, keeping numbers and abbreviations like "z. B." or "Nr. 7" intact
- [x] Producer/consumer queue: each sentence goes to Piper, then to an audio output or WAV writer, as soon as it is complete
- [x] Log the first-token and first-audio timestamps
- [x] Compare streaming and non-streaming first-audio time on 5 files
- **Commit:** `feat: sentence-level streaming LLM → TTS`
- **Tag:** `v0.1`
- **Note:** done on Sun 2026-11-29, ahead of the calendar date.
- **Splitter** (`pipeline/sentences.py`): a sentence ends at `.`, `!` or `?` only when whitespace and an uppercase letter, digit or quote follow, so it waits for the next character before cutting. Abbreviations ("z. B.", "bzw.", "e.g."), decimals ("3.5 bar"), times ("12.30 Uhr"), "Nr. 7" / "No. 7" (only before a number, so "The answer is no." still ends a sentence), German dates ("am 3. Dezember") and numbered list items stay intact. Line breaks always end a sentence, and Markdown markers are removed before Piper sees them. A run-on sentence is cut at a comma after 220 characters. 24 tests, most of them feed the text one character at a time (the worst case for streaming).
- **Streaming** (`pipeline/streaming.py`): the LLM stream is read in the caller thread, and finished sentences go through a queue to a Piper worker thread. Sinks: `WavSink` (one WAV with short pauses between sentences) and `PlaybackSink` (speaker, optional `sounddevice`, with its own thread so playback overlaps synthesis). `first_audio` is logged as a mark next to `llm_first_token`, and `LatencyLog` is now thread-safe.
- **Result** ([results/streaming.md](results/streaming.md), 5 files × 3 runs per mode, time from transcript to first audio):

  | | Whole answer (Day 4) | Streamed |
  |---|---|---|
  | Median first audio | 2.8 s | **1.2 s** |
  | Range of file medians | 2.3–4.0 s | 1.0–2.3 s |

  The gain grows with the answer length: the 22 s status answer (de_01) went from 4.0 s to 1.2 s. Ticket answers gain least (2.8 s → 2.3 s for de_02), because the first sentence only comes after the tool round. With streaming, the first audio comes ~0.5 s after the first LLM token: the LLM writes the first sentence, and Piper synthesizes it in ~0.2 s.
- **Open issues for Day 8:**
  - STT (~5–8 s on CPU, varying with background load) is now by far the largest stage. Without it, first audio is already under the 2 s target.
  - Answers are still long (up to 22 s of speech). Streaming hides this for the first audio, but the user still has to listen to all of it.

---

## Week 2: Measure, optimize, ship

### Day 6 · Wed 2026-12-02 · Test dataset + telemetry tool (3 h) ✅
- [x] `get_machine_telemetry(machine_id)`: live-looking sensor values (air/process temperature, speed, torque, tool wear, failure flags) taken from the AI4I 2020 dataset (see DATASETS.md), with unit tests
- [x] Write 30 DE and 30 EN test sentences that include machine names, line numbers, numbers and alarm codes: 24 per language cover the five tools, 3 are interpreter requests and 3 are general or out-of-scope questions (scored once those modes exist on Days 10–11)
- [x] Record them and save them to `eval/audio/{de,en}/NN.wav`
- [x] `eval/dataset.jsonl`: for each sentence, the reference transcript, the expected route (tool, interpreter or general), the expected function and the expected arguments
- **Commit:** `feat: machine telemetry tool (AI4I 2020) + 60 eval test sentences` (code done on Tue 2026-12-01, recordings on Wed 2026-12-02)
- **Recordings stay local:** `eval/audio/` is git-ignored, so my voice isn't published. The dataset, the recording script and all results are in the repo, so anyone can record their own set and rerun the eval.
- **Telemetry** (`functions/telemetry.py`): each machine has 10 consecutive AI4I records, one per minute. They were picked by `scripts/build_telemetry.py` to match the mock plant: machine 4 shows the heat dissipation failure behind its E-204 alarm, and machine 3 the 192 min of tool wear behind W-118. The tool returns °C, rpm, Nm, kW, tool wear and the share of tool life used, the temperature change over 10 minutes, and warnings from the rules that generated the dataset's failure labels (heat dissipation, power, overstrain, tool wear), in DE and EN. Machines that aren't running get a note that the values come from their last run.
- **Routing check** (qwen2.5:3b, 8 text questions): 7 of 8 went to the right tool at first. The model also called machine 6 "overheating" although it had no warnings. A one-line `assessment` in the result ("All values within the normal range, no warnings") fixed that.
- **Dataset** (`scripts/make_eval_dataset.py` → `eval/dataset.jsonl`): per language 5 line status, 5 alarm, 4 ticket, 5 telemetry and 5 handbook questions, 3 interpreter sentences with a reference translation, 2 general questions and 1 out-of-scope request. Free-text arguments (ticket description, handbook question) only have to be present. Handbook items also name the section that must be found, and BM25 finds it first for all 10. Tests keep the file in sync with the tool schemas. `scripts/record_eval.py` records the sentences from the microphone (Enter to start and stop, then keep, play back or redo).
- **Recordings:** all 60 by one speaker (non-native in both languages), 2.6–12 s each, quiet room, laptop microphone. Every file was checked with speech-to-text against its sentence. One file ended right on the last word, and Whisper returned nothing for it until it was recorded again with a short pause at the end.
- **First look at STT** (`small`, no tuning; the real numbers come on Day 7): English is mostly right (15 of 30 word-perfect). German is much weaker: 7 of 30 German files were detected as English ("Läuft Linie 4 gerade normal?" → "Love linear fiat gradenormal?"), and plant words are often misheard ("Ticket" → "Licket", "E-204" → "A204", "Spindel" → "Spündel").
- **Open issues for Day 7 and Day 8:**
  - German STT is the main weakness. Ideas for Day 8: limit language detection to DE and EN, put plant vocabulary into `initial_prompt`, try a larger model.
  - "Warum steht Maschine 4?" got no tool call (the model asked for more details), and "Is machine 8 running okay?" called `get_line_status` with line 8. Machine questions without a sensor word are the weak spot. The eval will show how often this happens.
  - German answers contain decimals with a point ("40.8 Nm"). Check how Piper reads them.

### Day 7 · Thu 2026-12-03 · Evaluation scripts + baseline (3 h) ✅ → **M3 reached**
- [x] `eval/wer.py`: compute WER with `jiwer` and text normalization (case, punctuation, numbers), per language
- [x] `eval/function_accuracy.py`: score whether the right function was called, whether the arguments match exactly, and whether the language was detected correctly
- [x] `eval/latency.py`: run every file N times and report p50/p95 for VAD, STT, LLM first token, first audio and total
- [x] Save the baseline numbers to `results/baseline.md`
- **Commit:** `eval: WER, function-call accuracy, latency p50/p95 baseline`
- **Method:** `python -m eval.latency --reps 3` plays each of the 60 recordings, followed by 1.5 s of silence, into the end-of-speech detector frame by frame, as a microphone would. The clock starts at the last speech frame, so the 500 ms end-of-speech wait counts toward first audio. It then runs VAD trim, STT and the streamed LLM → Piper answer, and writes one JSON line per run. Every tool question is also answered once from its reference text, which separates STT errors from LLM errors. The runner also flags turns that were cut off, when there is speech after the detected end. `python -m eval.baseline` writes [results/baseline.md](results/baseline.md), and a hand-written findings section survives regeneration. Normalization for WER: case, punctuation, hyphens, letter/digit splits ("E204" = "E-204") and number words up to 50 → digits. 25 new tests cover the scoring.
- **Baseline** (180 runs from audio, 161 of them with an LLM answer):

  | | p50 | p95 |
  |---|---|---|
  | STT | 4.0 s | 17.7 s |
  | LLM first token (from end of speech) | 6.8 s | 19.1 s |
  | **First audio** | **7.4 s** | **19.3 s** |

  | | DE | EN |
  |---|---|---|
  | WER | 60.6% | 19.5% |
  | Right tool + arguments, from audio | 42% | 76% |
  | Right tool + arguments, from text | 92% | 92% |

- **Findings:**
  - STT is 58% of the time to first audio, the LLM tool round 28%.
  - STT has a long tail. When Whisper's most likely language is neither German nor English, `stt.py` transcribes the file a second time, and one cut-off fragment took 50–60 s.
  - The 500 ms end-of-speech threshold cuts off 17 of 60 sentences, 13 of them German, because the speaker pauses mid-sentence.
  - 10 of 30 German files were detected as English.
  - From clean text the LLM gets 92% right in both languages, so speech recognition costs 50 points in German and 16 in English.
  - The 0.7 s to first token measured on Day 5 came from asking the same transcript several times in a row, which Ollama had cached. A new question takes ~1.9 s.
- **Day 8 order:** (1) choose DE/EN in one STT pass, (2) end-of-speech threshold, (3) faster STT setup + plant vocabulary in `initial_prompt`, (4) LLM time to first token.

### Day 8 · Fri 2026-12-04 · Optimization (3 h) ✅
Optimize the slowest stage first, based on the Day 7 measurements.
- [x] STT: try a smaller model, `compute_type="int8"`, a lower `beam_size`, and `initial_prompt` with machine vocabulary (this can also lower WER)
- [x] VAD: tune the end-of-speech silence threshold
- [x] LLM: shorter prompt, smaller model, `keep_alive`, warm-up call
- [ ] TTS: check the time to first sentence and the Piper settings. Only measured (0.4–0.5 s median, 7% of the total), not tuned, because it's the smallest stage
- [x] Re-run the evaluation after each change and keep a before/after row for each one in `results/latency.md`
- **Commit:** `perf: one-pass STT, encoder reuse, 1 s end of speech, compact tool results — first audio p95 19.3s → 8.7s`
- **Result** ([results/latency.md](results/latency.md), full report [results/day8.md](results/day8.md)):

  | | Day 7 | Day 8 |
  |---|---|---|
  | First audio p50 / p95 | 7.4 s / 19.3 s | **6.9 s / 8.7 s** |
  | STT p50 / p95 | 4.0 s / 17.7 s | 3.5 s / 4.2 s (2.1 s / 2.4 s with the laptop not short of RAM) |
  | WER DE / EN | 60.6% / 19.5% | **26.7% / 9.1%** |
  | German detected as German | 20/30 | **30/30** |
  | Right tool + arguments from audio, DE / EN | 42% / 76% | **60% / 82%** |

- **What changed:**
  - STT picks DE or EN from one detection pass and transcribes once. That removed the 20–60 s outliers.
  - Language detection and transcription now share one encoder run. The encoder processes a full 30 s window (~1.5 s on this CPU) for any question length, and faster-whisper fed the two steps windows one frame apart, so it ran twice. Saves 1.3 s.
  - Only temperature 0 is used (no re-decoding at higher temperatures).
  - German gets a ×300 weight in the DE/EN choice: 30/30 German detected and no English lost, on these recordings.
  - Plant vocabulary goes into the initial prompt.
  - End of speech after 1000 ms of silence instead of 500 ms. 2 sentences cut off instead of 17. Costs 0.5 s, buys most of the WER gain.
  - LLM: the reply-language note was a system message, which Ollama moves to the top of the prompt. It is now a user message at the end. Tool results go to the model in the reply language only, as compact JSON. Time to first token on reference text: p50 2.2 → 1.8 s, p95 3.4 → 2.35 s.
- **Rejected:** `base` model (−1.2 s, but English WER doubles and 7 English files are detected as German); beam size 1 (−0.2 s, +2 WER points); more CPU threads (slower).
- **Findings:**
  - Target still not reached (0 of 162 runs under 2 s). With STT at zero it would still be ~3.5 s, because end of speech (1.0 s), the LLM tool round (2.0 s) and the first sentence (0.5 s) add up. Further gains need architecture changes, listed in `results/latency.md`: transcribe while the user speaks, route clear data questions without the tool-call request, short acknowledgement.
  - The laptop had 0.5–0.9 GB of free RAM during the full run, and STT on the same files was ~1 s slower than earlier in the session.
  - The German weight is tuned on the eval recordings (one speaker) and needs checking on new voices.
  - Answers sometimes contain lists, markdown and alarm IDs ("A-1004"), which Piper reads out. Clean that up with the live UI on Day 9.
  - de_03 from text now calls `list_alarms` instead of `get_line_status` (DE from text 92% → 88%).
- **New tools:** `eval/stt_sweep.py` (compare STT settings in minutes instead of a 40 min full run) and `eval/llm_profile.py` (Ollama's own timings per request: tokens read and generated).

### Day 9 · Mon 2026-12-07 · Live push-to-talk + safety (3 h) ✅ → **M4** (after the browser microphone check)
- [x] `server/`: FastAPI + WebSocket app with push-to-talk from the microphone in DE and EN
- [x] Confirmation step: `create_ticket` asks "Soll ich das Ticket anlegen?" or "Shall I create the ticket?" before running
- [x] Load and warm up all models once at startup
- [x] Mode switch in the UI (assistant / interpreter), ready for Day 11
- **Commit:** `feat: live push-to-talk UI + confirmation before actions`
- **App** (`python -m server.app`, http://127.0.0.1:8000): one static page, with no build step and no frontend framework. Hold the button or Space to talk; the browser records the microphone (AudioWorklet), converts it to 16 kHz 16-bit PCM and sends it when the button is released. The server streams back the transcript, answer text, tool calls and one WAV per sentence, which the page plays back to back. Talking again stops the current answer. There is a text box for use without a microphone, a panel with the latest tickets, and the timings of the last turn. FastAPI + WebSocket instead of Gradio: sentence-by-sentence audio streaming and the confirmation buttons are simple here, and Gradio would add many dependencies.
- **Session** (`server/session.py`): one conversation, independent of the transport, and tested with fake models (10 tests, including a WebSocket round trip through the FastAPI test client). Models are shared and turns run one at a time (single-user local demo). Only the last 3 turns are kept, because Ollama silently cuts the *start* of a prompt longer than `num_ctx`, and that is where the system prompt and the tools are.
- **Confirmation** (`pipeline/confirm.py`): the confirm callback can now *defer* a data-changing tool. The turn then ends without a second LLM round, and the app reads the ticket back with a fixed sentence: "Soll ich das Ticket anlegen? Maschine 7, Priorität hoch: die Spindel ist überheizt." Only an explicit yes creates it, by voice ("ja", "passt", "yes", "go ahead") or with a button. A no wins over a yes in mixed answers. Anything longer than 6 words counts as a new question, which drops the ticket without creating it. Yes/no needs no LLM, and the reply uses the language of the original request. This also guards against the invented ticket descriptions from Days 3 and 4, because the user hears the description before anything is saved.
- **Interpreter mode** (`pipeline/interpreter.py`): a first version for the mode switch. The LLM translates without tools and Piper speaks in the other language. Glossary, voice switching and the evaluation follow on Day 11.
- **Speech clean-up from Day 8:** `list_alarms` no longer returns the record IDs ("A-1004") the model read out, and the prompt asks for the count plus only the critical alarms when there are more than three.
- **Result** ([results/live.md](results/live.md), 40 recordings through the WebSocket, timed from button release):

  | | Day 8 (hands-free) | Day 9 (push-to-talk) |
  |---|---|---|
  | First audio p50 / p95 | 6.94 s / 8.67 s | **5.14 s / 6.52 s** |
  | STT p50 | 3.49 s | 2.99 s |
  | Interpreter first audio p50 / p95 | n/a | 3.98 s / 4.33 s |
  | Spoken "ja" / "yes" to a ticket → first audio | n/a | 2.7–2.9 s (no LLM) |

  Push-to-talk removes the 1.0 s end-of-speech wait. STT was also faster in this session (see the RAM note on Day 8).
- **Findings:**
  - Ollama reloads the model when `num_ctx` changes. The first interpreter used 1024 instead of 3072, and the first translation took 11.7 s to its first token. With the same value it takes 0.3–0.9 s after STT.
  - Reading the ticket back makes STT errors visible before they are saved ("Trockenoffen heißt nicht mehr").
  - A short "Yes." is detected as German (×300 weight from Day 8). This is harmless here because yes/no words are matched in both languages.
- **Live test:** `scripts/live_client.py` sends WAV files over the same WebSocket as the browser (used for the numbers above and for the spoken yes/no). The browser part (microphone capture, resampling, playback) is not covered by automated tests and still needs a check by hand in Chrome or Edge. M4 counts as reached after that check.

### Day 10 · Tue 2026-12-08 · Company knowledge base + general chat (3 h) ✅ (done 2026-12-10)
Goal: any company can use the assistant by adding its own documents and settings, without code changes.
- [x] `companies/<name>/company.yaml`: company and assistant name, languages, enabled tools, document folder, data source, and a vocabulary list for STT (`initial_prompt`, so machine and product names are recognized)
- [x] `ask_manual` becomes `ask_knowledge`: indexes every `.md`, `.txt` and `.pdf` in the company's document folder (SOPs, handbooks, safety rules, product sheets), split into sections, BM25 search, every answer cites its document and section (`pypdf` for PDFs, free)
- [x] Data adapter interface for the shop-floor tools: the mock JSON is one adapter; a real plant would plug in its MES, ERP or OPC UA here. The README explains how
- [x] General chat fallback: when no tool and no document fits, the LLM answers from general knowledge, starts with "Allgemein gesagt…" or "Generally speaking…", and keeps it short. Never for safety procedures or plant facts: those must come from the documents or tools, otherwise it says it doesn't know
- [x] Second example company in a different industry (e.g. a food packaging plant) with its own config and 3–4 documents, to show the switch works
- [x] Tests for document loading, citations, routing to general chat, and the "no safety answers from general knowledge" rule
- **Commit:** `feat: company knowledge base from config + documents, general chat fallback`
- **Companies:** `muster_metall` (the plant from Days 1–9, now the default) and `muster_feinkost` (chilled food packaging: 3 lines, 8 machines, its own alarm codes). The food plant has no sensor data, so `get_machine_telemetry` is left out of its `tools` list and disappears from the schemas, the dispatch and the prompt. The system prompt and the tool schemas are built from the company: names, line and machine numbers (taken from the adapter's data), enabled tools, and who to ask. Chosen with `--company` or `COMPANY`. The metal plant's STT vocabulary gives exactly the Day 8 Whisper prompts, so earlier numbers stay comparable.
- **Documents** (`functions/knowledge.py`): Markdown is split at `##` headings (`[ID] Title` keeps its ID), text at short title lines, PDF per page. `name.de.md` + `name.en.md` are paired by section ID, as the handbook was. Single-language documents come back as they are, marked `text_language`, and the LLM answers in the user's language. Citations are `file#section`. Sections are cut at 900 characters for the LLM. The food plant has 6 files in 3 formats: paired Markdown for alarms and hygiene, a German-only `.txt` SOP for allergen changeover, and an English product-sheet PDF written by `scripts/make_product_sheets_pdf.py`.
- **Data adapter** (`functions/adapters.py`): `lines`, `machines`, `alarms`, `tickets`, `add_ticket`, `machine_telemetry`. The tools validate and shape the results, and the adapter only delivers the data. A test plugs in a fake MES adapter with line 7 and machine 70.
- **General chat and the safety rule:** general questions get a short marked answer. The marker rule is repeated in the reply-language note before the first request, because from the system prompt alone the 3B model never used it (0/4 → 4/4). It is left out when a document was found up front, after "Allgemein gesagt" appeared in front of a lockout procedure. Safety questions (regex in DE + EN) that the documents don't cover get a fixed reply ("… please ask your shift leader or quality assurance") without an LLM call. This is enforced in code, not left to the prompt. Each turn reports its route (tool, document, general, safety_refusal, confirm), and the UI shows it together with the cited sections.
- **Result** ([results/routes.md](results/routes.md), text check with qwen2.5:3b, `python -m eval.routes`):

  | | Muster Metallbau (54 questions) | Muster Feinkost (14 questions) |
  |---|---|---|
  | Right route | 52/54 (96%) | 14/14 |
  | Function + args | 44/48 (92%, Day 8: 92%) | 10/10 |
  | General answers marked | 4/4 | 2/2 |
  | Safety refusals without an LLM call | n/a | 2/2 |

  The live app with `--company muster_feinkost` started in 12.7 s, answered "Was bedeutet der Alarm E-710?" from `alarms.de.md#E-710` and spoke the safety refusal after 0.5 s.
- **Findings:**
  - The two wrong routes are the out-of-scope requests ("order safety gloves"): the model talks about the PPE section instead of saying it can't order anything.
  - BM25 also returns weak one-word matches ("charge" matches the German "Charge" = batch), and no score threshold separates them from real hits (a real hit scored 2.2, junk hits 2.8–4.2). The safety guard therefore only covers questions with no match at all.

### Day 11 · Wed 2026-12-09 · Interpreter mode + evaluation of the new modes (3 h) ✅ (done 2026-12-11) → **M5 reached**
- [x] Interpreter mode: German speech → spoken English and the other way round, e.g. for a worker talking to a foreign service technician. Switched on by voice ("Dolmetscher-Modus", "interpreter mode") or in the UI
- [x] Company glossary from `company.yaml` so technical terms are translated consistently ("Spindel" → "spindle") and alarm codes, machine names and numbers stay unchanged
- [x] Translation quality: chrF on FLEURS DE↔EN sentence pairs (free, already in DATASETS.md), plus the interpreter sentences from Day 6
- [x] Latency of interpreter mode (first audio p50/p95), same method as Day 7
- [x] Re-run the Day 7 evaluation with the new routes: tool vs. document vs. general chat vs. interpreter
- **Commit:** `feat: DE↔EN interpreter mode with company glossary + eval`
- **Glossary** (`pipeline/interpreter.py`): `glossary:` in `company.yaml` maps German to English terms (23 for the metal plant, 19 for the food plant) and is used in both directions. Only the terms found in a sentence go along with it ("Translate into English. Glossary: Spindel = spindle"), in the user message. The system prompt stays the same for every sentence, so Ollama keeps its cached prefix. German terms also match inside compounds and inflected forms ("Spindellager"), short ones only as whole words ("Lager" doesn't match "Lagerhalle"), and the longest match wins ("Kühlmittelfilter" before "Kühlmittel"). The UI shows the terms used.
- **Switching by voice:** short utterances (at most 6 words) such as "Dolmetscher-Modus", "interpreter mode", "Assistent-Modus" or "Dolmetscher aus" switch the mode in code, without an LLM call, and the app confirms in the speaker's language. Switching drops a pending ticket question without creating anything.
- **Translation quality** ([results/interpreter.md](results/interpreter.md), `python -m eval.interpreter`; FLEURS pairs from `scripts/fetch_datasets.py --pairs-only`, 347 pairs joined on the FLoRes sentence id, the first 100 used in both directions):

  | chrF | DE → EN | EN → DE |
  |---|---|---|
  | FLEURS (general Wikipedia sentences) | 65.2 | 53.4 |
  | Shop floor, 40 sentences, without glossary | 57.8 | 47.2 |
  | Shop floor, with glossary | **82.2** | **67.0** |
  | Plant terms right, without → with glossary | 29% → **100%** | 17% → **100%** |

  Without the glossary the 3B model invents words: "Spannfutter" → "spring feed", "milling cutter" → "Schädlingsabzug", "cartoner" → "Kartoffelmaschine". Alarm codes, machine names and numbers came through unchanged in all shop-floor sentences.
- **Chinese in translations:** qwen2.5 switched to Chinese mid-sentence in 3 of 292 translations ("…Siegelnaht停机了。"). A prompt rule did not change the rate, so these characters are now dropped from the stream before Piper sees them.
- **From audio** ([results/day11.md](results/day11.md), 60 recordings, one run each in three parts because the laptop is short of RAM):

  | | p50 | p95 |
  |---|---|---|
  | Interpreter first audio (from end of speech) | **4.97 s** | **5.15 s** |
  | Assistant first audio | 6.41 s | 7.29 s |
  | of which: general answer / tool / document | 5.13 / 6.55 / 6.40 s | 5.62 / 7.30 / 8.15 s |

  Right route from audio: **87%** (tool 87%, document 80%, general 83%, interpreter 100%), against 96% from text. Interpreter chrF from audio: 46 (DE → EN) and 61 (EN → DE), against 75 and 69 from text: German STT errors ("Kühlmittelfilter" → "Kohlmetterfelder") can't be translated back.
- **Fix found by the audio run:** the up-front document search matched a fixed list of German verbs, and STT writes colloquial or misheard forms ("Wie wechsel ich das Werkzeug", "Wie sitze ich den Not-Aus zurück"). The pattern now accepts any verb in "wie … ich/man". Document questions from audio: 5/10 → 8/10, all routes 83% → 87%; the text route check is unchanged (52/54, 14/14). The numbers above are from the run after the fix.
- **Findings:**
  - Interpreter mode is the fastest path, because a translation needs no tool round (first LLM token ~0.2 s after STT). In the live app without the 1 s end-of-speech wait it would be about 4 s (estimate, not measured).
  - Latency is 0.3–0.5 s above Day 8 in every stage including STT, because the laptop was short of RAM; WER and function accuracy are close to Day 8 (right tool + arguments from audio DE 58% / EN 75%, Day 8: 60% / 82% over three runs).
  - The weakest part from audio is still German STT, in both modes.

### Day 12 · Thu 2026-12-10 · Results + release (3 h) ✅ → **M6 reached**
- [x] `results/`: latency chart (p50/p95 per stage, before/after), WER table and function-accuracy table. `scripts/make_charts.py` draws two SVG charts (light + dark) from the raw eval records, with no plotting library: first audio p50/p95 per version, and the median parts of first audio
- [x] README: architecture diagram (Mermaid), quickstart, results tables, whether the target was reached, limitations
- [x] README section "Use it in your company": add documents, write `company.yaml`, connect a data adapter, what stays local, what it can't do
- [x] Record a 2–3 min demo video with one DE and one EN query, a tool call, a document question, the confirmation step, interpreter mode and a switch to the second example company
- **Demo video:** 3:57, attached to the [v1.0 release](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/releases/tag/v1.0). Playwright drives the real live app in Edge; the questions are Windows voices played into the page's microphone, and the answer audio is the app's own Piper output. Waits are not cut, only the two answers longer than 20 s are shortened (marked in the video). First audio in the video: 2.6–9.1 s.
- **Found while recording:** with Brave and VS Code open (~0.7 GB free RAM) STT took 7–11 s instead of ~3 s. And the allergen changeover question was answered from general knowledge with a wrong order: safety questions the documents cover were left to the model. Fixed (`fix: safety questions covered by the company documents are answered from them`): they now search the documents up front like how-to questions. The Day 11 eval numbers are from before this fix.
- **Done:** video finished and released on Mon 2026-12-21, after the calendar date.
- **Tag:** `v1.0` and publish a GitHub release ✅
- **Commit:** `docs: README with results + demo video`

---

## Results (filled in as I go)

| Stage | Baseline p50 (Day 7) | Baseline p95 | Optimized p50 (Day 8) | Optimized p95 |
|---|---|---|---|---|
| VAD (end-of-speech) | 0.51 s | 0.54 s | 0.99 s | 1.02 s |
| STT | 3.99 s | 17.69 s | 3.49 s | 4.24 s |
| LLM first token | 6.82 s | 19.06 s | 6.39 s | 7.79 s |
| First audio | 7.36 s | 19.34 s | 6.94 s | 8.67 s |
| First audio, live push-to-talk (Day 9) | | | 5.14 s | 6.52 s |
| First audio, hands-free (Day 11, final) | | | 6.41 s | 7.29 s |
| Interpreter first audio (Day 11) | | | 4.97 s | 5.15 s |
| Interpreter first audio, live (Day 9) | | | 3.98 s | 4.33 s |
| **Target: first audio p95 ≤ 2.0 s** | | | | not reached |

| Metric | DE | EN |
|---|---|---|
| Word error rate: Day 7 → final (Day 11) | 60.6% → 25.9% | 19.5% → 9.1% |
| Language detection accuracy: Day 7 → final | 20/30 → 30/30 | 30/30 → 30/30 |
| Function-call accuracy (name + args), audio: Day 7 → Day 8 | 42% → 60% | 76% → 82% |
| Function-call accuracy (name + args), text | 88% | 92% |
| Route accuracy, text (tool / document / general / safety, Day 10) | 26/27 · food plant 8/8 | 26/27 · food plant 6/6 |
| Route accuracy from audio, incl. interpreter (Day 11) | 87% (52/60, both languages) | |
| Interpreter chrF into this language: FLEURS · shop floor with glossary (Day 11) | 53.4 · 67.0 | 65.2 · 82.2 |

---

## Nice-to-have (only if time remains)
- [ ] Interrupting the assistant while it speaks (barge-in)
- [ ] Wake word
- [ ] Web UI polish

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Audio device issues on Windows | Build and test on WAV files first, add the microphone only on Day 9 |
| Manual search returns the wrong section | Return the source section with the answer; check manual questions in the Day 7 eval |
| Optimizing the wrong stage | Measure first on Day 7 and fix the slowest stage first |
| Misrecognized commands trigger actions | Confirm before any action that changes something |
| Falling behind schedule | Nice-to-haves are cut first; the must-haves are done by Day 9, the company features follow on Days 10–11 |
| General chat states something wrong as if it were company fact | General answers are marked ("Generally speaking…"), kept short, and never used for safety or plant data; tested on Day 10 |
| A 3B local model knows little outside the company data | Company answers come from documents and tools, not the model's memory; the optional Claude backend is compared on Day 11 if time allows |
| Company documents are confidential | Everything runs locally (Ollama, BM25, Piper): no document leaves the machine unless the Claude backend is chosen |
