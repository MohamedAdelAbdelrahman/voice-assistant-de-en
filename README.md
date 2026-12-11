# Real-time Voice Assistant (DE + EN)

[![tests](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/actions/workflows/tests.yml/badge.svg)](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/actions/workflows/tests.yml)

A voice assistant for the shop floor. Ask in German or English ("Wie ist der Status von Linie 2?", "Create a maintenance ticket for machine 7.") and get a spoken answer in the same language. It answers from the company's own data and documents, and a new company is set up with a config file and a folder of documents, without code changes. Response time is measured and optimized one stage at a time.

```
Silero VAD → faster-whisper (STT + language ID) → local LLM (Ollama) + function calling ─┬─ get_line_status / list_alarms / create_ticket
                                                                                         ├─ get_machine_telemetry (AI4I 2020 data)
                                                                                         └─ ask_knowledge (search over the company's documents)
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
python -m eval.routes                              # text check: tool / document / general / safety route per question
python -m eval.interpreter                          # interpreter: chrF on FLEURS + shop-floor sentences, with/without glossary
pytest

# live push-to-talk app in the browser (microphone)
python -m server.app                               # loads + warms up all models, then http://127.0.0.1:8000
python -m server.app --company muster_feinkost     # the second example company (food packaging)
python scripts/live_client.py eval/samples/*.wav   # or drive it with WAV files instead of the microphone
```

## Live push-to-talk app

`python -m server.app` loads Silero VAD, faster-whisper, both Piper voices and the LLM once, warms them up, and then serves one page at http://127.0.0.1:8000. Hold the button (or Space) and speak German or English. The answer is spoken sentence by sentence as the LLM writes it, and talking again interrupts it. FastAPI + one WebSocket: the browser sends 16 kHz PCM when the button is released, and the server streams back the transcript, tool calls, answer text and one WAV per sentence. There is a text box for use without a microphone, and the last turn's timings are shown next to the chat.

**Confirmation before actions.** The assistant never creates a ticket on its own. When the LLM asks for `create_ticket`, the turn ends and the app reads the ticket back with a fixed sentence: *"Soll ich das Ticket anlegen? Maschine 7, Priorität hoch: die Spindel ist überheizt."* Only an explicit "ja" or "yes" (spoken or as a button) creates it, and "nein", "cancel" or a new question drops it. The yes/no step needs no LLM call, and the user hears speech recognition errors in the description before anything is saved.

**Interpreter mode**, for example a worker and a foreign service technician: German speech comes out as spoken English and the other way round. Switch with the buttons at the top or by voice ("Dolmetscher-Modus", "interpreter mode"; back with "Assistent-Modus" or "Dolmetscher aus"). Spoken commands are matched in code, without an LLM call, and only in short utterances. The company glossary (`glossary:` in `company.yaml`, German → English, used both ways) keeps technical terms consistent: the terms found in a sentence are sent along with it ("Spindel = spindle"), and the UI shows them. Without the glossary the 3B model got 29% of plant terms right into English and 17% into German ("Spannfutter" → "spring feed"); with it, 64 of 64. chrF on the shop-floor sentences rises from 58 to 82 (DE → EN) and from 47 to 67 (EN → DE); on general FLEURS sentences it is 65 and 53 ([results/interpreter.md](results/interpreter.md), `python -m eval.interpreter`). A translation starts after ~0.2 s of LLM time.

Latency from button release to the first spoken word: p50 5.1 s, p95 6.5 s on 40 recordings ([results/live.md](results/live.md)). Push-to-talk saves the 1 s end-of-speech wait of the hands-free pipeline. The 2 s target is not reached yet: STT (~3 s on CPU) and the LLM tool round (~2 s) are the remaining large parts.

## Company knowledge base and config

Everything plant-specific lives in one folder per company:

```
companies/muster_feinkost/
  company.yaml      company and assistant name, languages, enabled tools, data source, STT vocabulary
  docs/             alarms.de.md + alarms.en.md, hygiene.de.md + hygiene.en.md, allergen_umstellung.txt, product_sheets.pdf
  data/             shopfloor.json (mock MES snapshot)
```

Two fictional example companies are included: `muster_metall` (metal parts: presses, CNC mills, welding; the default) and `muster_feinkost` (chilled food packaging: slicer, thermoformer, metal detector; no sensor data, so its telemetry tool is switched off). The same code serves both; `--company` or the `COMPANY` environment variable picks one.

**Documents (`ask_knowledge`).** Every `.md`, `.txt` and `.pdf` in `docs/` is split into sections and indexed with BM25 at startup (`functions/knowledge.py`, `pypdf` for PDFs). Markdown is split at `##` headings, text files at short title lines, PDFs per page. `name.de.md` and `name.en.md` are one document in two languages: a question in either language finds the section, and the text comes back in the reply language. A document in only one language is returned as it is, and the LLM answers in the user's language. Every hit carries its source (`hygiene.en.md#HYG-GLASS`, `product_sheets.pdf#page-2`), which the UI shows next to the answer. BM25 needs no extra model, takes about a millisecond, and copes with STT spellings of alarm codes ("E 204", "E204") and German compounds.

qwen2.5:3b often answered how-to and safety questions from general knowledge instead of calling the tool (7/10 on a Day 4 text check). The Ollama backend therefore runs the document search up front when a question is clearly a how-to or safety question, which brought that check to 10/10.

**Data adapter.** The shop-floor tools never read the JSON directly. They go through a small interface in `functions/adapters.py` (`lines`, `machines`, `alarms`, `tickets`, `add_ticket`, `machine_telemetry`). The mock JSON is one adapter. A real plant writes its own, for example one that calls the MES or ERP REST API or reads machine states from OPC UA, registers it in `ADAPTERS` and names it in `company.yaml`. Valid line and machine numbers in the tool schemas and the prompt come from the adapter's data.

**General questions and safety.** A question that is not about the plant ("What is torque, actually?") gets a short answer from the model's general knowledge, which starts with "Generally speaking," or "Allgemein gesagt,". Plant facts and procedures always come from the tools and documents. Safety questions are never answered from general knowledge, and this rule is enforced in code, not only in the prompt: if a question is about safety and the documents have no matching section, the app answers with a fixed sentence ("I can't find this in the company documents … please ask your shift leader or quality assurance") and the LLM is not called.

Text check with the real model (`python -m eval.routes`, [results/routes.md](results/routes.md)): 52/54 questions of the eval set take the right route for the metal plant, and 14/14 for the food plant. Function + argument accuracy is unchanged from Day 8 (92%).

## Sentence-level streaming

The answer is spoken while the LLM is still writing it. `pipeline/sentences.py` splits the token stream into sentences without breaking abbreviations, decimals or dates ("z. B.", "Nr. 7", "3.5 bar", "am 3. Dezember"). `pipeline/streaming.py` hands each finished sentence through a queue to a Piper worker thread. On 5 sample files this brought the median time from transcript to first audio down from 3.3 s to 1.3 s ([results/streaming.md](results/streaming.md)).

## Licences

This project is licensed under the GNU GPL v3.0 (see [LICENSE](LICENSE)), the same licence as its TTS dependency. Code dependencies include Piper TTS (`piper-tts`, GPL-3.0), used unmodified. The voices are `de_DE-thorsten-medium` (CC0) and `en_US-ljspeech-medium` (public domain); datasets and their licences are listed in [DATASETS.md](DATASETS.md).

## Repo structure

```
pipeline/   vad, stt, llm, tts, sentence streaming + latency timing
companies/  one folder per company: company.yaml, documents, mock data
functions/  tools, document search, data adapters, company config
server/     live push-to-talk app (FastAPI + WebSocket, one static page)
eval/       test recordings, WER + latency scripts
results/    latency tables and charts
scripts/    CLI entry points
```
