# Real-time Voice Assistant (DE + EN)

[![tests](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/actions/workflows/tests.yml/badge.svg)](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/actions/workflows/tests.yml)

A voice assistant for the shop floor that runs completely on a laptop. You ask in German or English ("Wie ist der Status von Linie 2?", "Create a maintenance ticket for machine 7.") and get a spoken answer in the same language. It answers from the company's own data and documents, and a new company is set up with a config file and a folder of documents, without code changes. It also works as a German ↔ English interpreter that uses the company's terminology. Response time and accuracy were measured on 60 recorded questions and improved one stage at a time ([ROADMAP.md](ROADMAP.md) has the day-by-day log).

Everything is free and local: Silero VAD, faster-whisper, `qwen2.5:3b` via Ollama on a 4 GB GTX 1650, and Piper TTS. No audio or document leaves the machine. A Claude API backend is optional.

**Demo video (4 min):** the live app on a laptop, with a German and an English status question, an alarm code answered from the handbook, a ticket with confirmation, interpreter mode, and a second company (food plant) running from its own config. Waits are not cut; German lines have English subtitles. [Download demo.mp4 from the v1.0 release](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/releases/download/v1.0/demo.mp4)

[![Demo: the live app asking for confirmation before it creates a ticket](results/demo_still.jpg)](https://github.com/MohamedAdelAbdelrahman/voice-assistant-de-en/releases/download/v1.0/demo.mp4)

## Architecture

```mermaid
flowchart LR
    mic["🎤 Push-to-talk<br/>(browser, 16 kHz PCM)"] -->|WebSocket| vad["Silero VAD<br/>trim silence"]
    vad --> stt["faster-whisper small<br/>STT + language ID (DE/EN)<br/>plant vocabulary prompt"]
    stt --> mode{mode}
    mode -->|assistant| llm["qwen2.5:3b (Ollama)<br/>function calling"]
    mode -->|interpreter| tr["qwen2.5:3b<br/>translate + company glossary"]
    llm <--> tools["Tools via data adapter<br/>get_line_status · list_alarms<br/>get_machine_telemetry · create_ticket"]
    llm <--> kb["ask_knowledge<br/>BM25 over company docs<br/>(.md / .txt / .pdf)"]
    llm -->|create_ticket| confirm["Read back + 'ja / yes'<br/>before saving"]
    llm --> split["sentence splitter<br/>(streaming)"]
    tr --> split
    split --> tts["Piper TTS<br/>thorsten (DE) · ljspeech (EN)"]
    tts -->|WAV per sentence| mic
    cfg[("companies/name/<br/>company.yaml · docs/ · data/")] -.-> tools
    cfg -.-> kb
    cfg -.-> stt
    cfg -.-> tr
```

The answer is spoken while the LLM is still writing it: each finished sentence goes straight to TTS. Safety questions without a matching document get a fixed referral instead of an LLM answer, and tickets are only saved after a spoken or clicked "yes".

## Results

All numbers come from 60 recordings by one non-native speaker of both languages, recorded with a laptop microphone (30 DE, 30 EN: line status, alarms, telemetry, tickets, document questions, general questions, interpreter sentences). They were run on a laptop with a GTX 1650 (4 GB) for the LLM and everything else on the CPU. Raw records, per-file transcripts and failures are in [`results/`](results/). The charts are regenerated with `python scripts/make_charts.py`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/chart_first_audio_dark.svg">
  <img alt="Time to first audio, p50 and p95 per version: Day 7 baseline 7.4 / 19.3 s, Day 8 6.9 / 8.7 s, Day 9 live push-to-talk 5.1 / 6.5 s, Day 11 6.4 / 7.3 s, interpreter live 4.0 / 4.3 s, interpreter hands-free 5.0 / 5.1 s; target 2.0 s" src="results/chart_first_audio.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/chart_parts_dark.svg">
  <img alt="Median parts of the time to first audio per version: end-of-speech wait, STT, LLM to first token, first sentence synthesized" src="results/chart_parts.svg">
</picture>

### Latency: time to first audio

| | p50 | p95 | Runs | Details |
|---|---|---|---|---|
| Day 7 baseline, hands-free (from end of speech) | 7.36 s | 19.34 s | 161 | [baseline.md](results/baseline.md) |
| Day 8 optimized, hands-free | 6.94 s | 8.67 s | 162 | [day8.md](results/day8.md), [latency.md](results/latency.md) |
| **Day 9 live app, push-to-talk (from button release)** | **5.14 s** | **6.52 s** | 40 | [live.md](results/live.md) |
| Day 11 final, hands-free | 6.41 s | 7.29 s | 54 | [day11.md](results/day11.md) |
| Interpreter, live app | 3.98 s | 4.33 s | 6 | [live.md](results/live.md) |
| Spoken "ja" / "yes" to confirm a ticket (no LLM) | 2.7–2.9 s | | | [live.md](results/live.md) |

| Median part (Day 11, hands-free) | Time | Share |
|---|---|---|
| End-of-speech wait | 0.99 s | 15% |
| VAD trim + STT | 3.09 s | 48% |
| LLM to first token, incl. tool round | 1.85 s | 29% |
| First sentence synthesized | 0.48 s | 7% |

**Target: first audio p95 ≤ 2.0 s. Not reached.** The p95 dropped from 19.3 s to 8.7 s hands-free and to 6.5 s in the live app. The Day 8 changes that did it were one transcription pass instead of a second one for uncertain languages, greedy decoding at temperature 0 only, reusing the encoder output of language detection (−1.3 s), and a shorter, stable LLM prompt that Ollama can keep cached (compact tool results in the reply language only, the reply-language note as a user message) ([latency.md](results/latency.md) has one row per change). What is left is structural. Whisper encodes a 30 s window for any utterance, so STT takes about 3 s on this CPU however short the question is. The tool round, where the LLM decides on a tool and then reads its result, takes about 2 s on a 3B model. Even with STT at zero, a tool answer would take about 3.5 s. Getting under 2 s on this hardware needs changes to the architecture, not to settings. The next steps are listed under [Limitations](#limitations).

### Accuracy

| Metric | Day 7 DE | Day 7 EN | **Final DE** | **Final EN** |
|---|---|---|---|---|
| Word error rate | 60.6% | 19.5% | **25.9%** | **9.1%** |
| Language detected correctly | 20/30 | 30/30 | **30/30** | **30/30** |
| Right tool + arguments, from audio (48 tool questions) | 42% | 76% | **60%** | **82%** |
| Right tool + arguments, from text (the LLM alone) | | | 88% | 92% |

| Metric | Final |
|---|---|
| Right route from audio: tool / document / general / interpreter (60 recordings) | **87%** (52/60) |
| Right route from text: metal plant · food plant | 52/54 · 14/14 |
| Interpreter chrF on shop-floor sentences with glossary: DE → EN · EN → DE | 82.2 · 67.0 |
| Interpreter chrF on general FLEURS sentences: DE → EN · EN → DE | 65.2 · 53.4 |
| Plant terms translated right, without → with glossary: into EN · into DE | 29% → 100% · 17% → 100% |

Function accuracy from audio is the Day 8 run (3 runs per file). The Day 11 run with 1 run per file gave 58% / 75% (±4 points per question). The gap between "from audio" and "from text" is what speech recognition costs: on the reference text the same model picks the right tool and arguments 88–92% of the time. Most German errors start in STT ("Wie heißt ist Maschine 4 gerade?" for "Wie heiß ist Maschine 4 gerade?"). German WER went from 61% to 26% because of three changes. A 1000 ms end-of-speech wait instead of 500 ms cut off 2 sentences instead of 17. A German weight in the DE/EN language choice made all 30 German files come out as German. A plant vocabulary prompt taken from `company.yaml` did the rest.

## Quickstart

Windows or Linux, Python 3.12, [Ollama](https://ollama.com) installed.

```bash
py -3.12 -m venv .venv                 # Linux: python3.12 -m venv .venv
.venv\Scripts\activate                 # Linux: source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b                 # local LLM, ~2 GB, free

python -m server.app                   # loads + warms up all models (Piper voices download on first use)
# open http://127.0.0.1:8000, hold the button (or Space) and ask:
#   "Wie ist der Status von Linie 2?"  ·  "What does alarm E-204 mean?"  ·  "Dolmetscher-Modus"
python -m server.app --company muster_feinkost   # the second example company (food packaging)
```

More entry points:

```bash
python scripts/run_file.py eval/samples              # WAV files -> transcript, tool call, answer (no browser)
python scripts/run_file.py eval/samples --llm claude # optional Claude API backend, key in .env
python scripts/live_client.py eval/samples/*.wav     # drive the live app with WAV files instead of a microphone
pytest                                               # unit tests (also run in CI)

# evaluation (your own recordings: scripts/record_eval.py, sentences in eval/dataset.jsonl)
python -m eval.latency --reps 3 && python -m eval.baseline   # WER, function accuracy, latency per stage
python -m eval.routes                                # text check: tool / document / general / safety route
python -m eval.interpreter                           # interpreter chrF on FLEURS + shop-floor sentences
python scripts/make_charts.py                        # the two charts above
```

## Use it in your company

The assistant knows nothing about the example plants in its code. Everything plant-specific lives in one folder, so it can be used in any industry where people ask questions about their own lines, machines and procedures.

**1. Create a folder** next to the examples (or anywhere, and pass its path to `--company`):

```
companies/acme/
  company.yaml
  docs/      your documents: .md, .txt, .pdf
  data/      only if you use the JSON adapter
```

**2. Write `company.yaml`.** A shortened version of [`companies/muster_feinkost/company.yaml`](companies/muster_feinkost/company.yaml):

```yaml
name: ACME Verpackung GmbH
assistant_name: Lena
languages: [de, en]
tools: [get_line_status, list_alarms, create_ticket, ask_knowledge]   # leave out what you don't have
documents: docs
data:
  adapter: json                       # or the name of your own adapter (step 4)
  shopfloor: data/shopfloor.json
contact:                              # who safety questions are referred to
  de: die Schichtleitung
  en: your shift leader
vocabulary:                           # words Whisper should expect: machine names, product names, codes
  de: [Linie 2, Tiefziehmaschine, Siegeltemperatur]
  en: [Line 2, thermoformer, sealing temperature]
glossary:                             # interpreter mode: German -> English, used in both directions
  Tiefziehmaschine: thermoformer
  Siegelnaht: seal
```

**3. Add documents.** Drop manuals, alarm lists, SOPs and safety rules into `docs/`. Markdown is split at `##` headings, text files at short title lines, PDFs per page, and everything is indexed with BM25 at startup. If you have both languages, name them `name.de.md` and `name.en.md` and they become one document in two languages. A document in only one language still works, and the answer is given in the user's language. Every answer names its source (`hygiene.en.md#HYG-GLASS`, `product_sheets.pdf#page-2`).

**4. Connect your data.** The tools never read data directly. They go through a small adapter interface in [`functions/adapters.py`](functions/adapters.py): `lines()`, `machines()`, `alarms()`, `tickets()`, `add_ticket()`, `machine_telemetry()`. The included JSON adapter reads a snapshot file. For a real plant you write one class, for example one that calls your MES or ERP REST API or reads machine states over OPC UA. You then register it in `ADAPTERS` and name it under `data.adapter`. Valid line and machine numbers in the tool schemas and the prompt come from the adapter, so nothing else changes.

**5. Run and check it.** `python -m server.app --company acme`. Before people rely on it, write your own questions into a routes file like [`eval/routes_feinkost.jsonl`](eval/routes_feinkost.jsonl) and run `python -m eval.routes`. Then record 20–30 real questions from the shop floor with `scripts/record_eval.py` and measure WER and function accuracy with your speakers, your microphone and your noise.

**What stays local.** Audio, transcripts, documents, plant data and tickets never leave the machine with the default backend: STT, LLM and TTS all run locally, and the server listens on `127.0.0.1` only. With `--llm claude`, the transcript, tool results and document sections are sent to the Claude API.

**What it can't do (yet).**
- It doesn't write anything back except tickets, and only after a confirmation. It can't change machine states.
- Your MES, ERP or OPC UA connection is a class you write. Only the JSON adapter is included.
- It has no logins, roles or multi-user sessions: it's a single-user app on localhost. Put it behind your own authentication before you open it to a network.
- It answers safety questions only from your documents. With no matching section it refers the user to the `contact` person, which is on purpose.
- General-knowledge answers come from a 3B model and can be wrong. They are marked ("Generally speaking, …").
- It speaks German and English only (Whisper and Piper support more, but the prompts, the eval and the voices are set up for these two).

## Live push-to-talk app

`python -m server.app` loads Silero VAD, faster-whisper, both Piper voices and the LLM once, warms them up, and then serves one page at http://127.0.0.1:8000. Hold the button (or Space) and speak German or English. The answer is spoken sentence by sentence as the LLM writes it, and talking again interrupts it. It uses FastAPI and one WebSocket. The browser sends 16 kHz PCM when the button is released, and the server streams back the transcript, tool calls, answer text and one WAV per sentence. There is a text box for use without a microphone, and the last turn's timings are shown next to the chat.

**Confirmation before actions.** The assistant never creates a ticket on its own. When the LLM asks for `create_ticket`, the turn ends and the app reads the ticket back with a fixed sentence: *"Soll ich das Ticket anlegen? Maschine 7, Priorität hoch: die Spindel ist überheizt."* Only an explicit "ja" or "yes" (spoken or as a button) creates it, and "nein", "cancel" or a new question drops it. The yes/no step needs no LLM call, and the user hears speech recognition errors in the description before anything is saved.

**Interpreter mode** is meant for situations like a worker talking to a foreign service technician: German speech comes out as spoken English and the other way round. Switch with the buttons at the top or by voice ("Dolmetscher-Modus", "interpreter mode"; back with "Assistent-Modus" or "Dolmetscher aus"). Spoken commands are matched in code, without an LLM call, and only in short utterances. The company glossary (`glossary:` in `company.yaml`) keeps technical terms consistent. The terms found in a sentence are sent along with it ("Spindel = spindle"), and the UI shows them. Without the glossary the 3B model got 29% of plant terms right into English and 17% into German ("Spannfutter" → "spring feed"); with it, 64 of 64. On general FLEURS sentences the chrF is 65 (DE → EN) and 53 (EN → DE) ([results/interpreter.md](results/interpreter.md)). Interpreter mode needs the local Ollama backend.

## Company knowledge base

Two fictional example companies are included. `muster_metall` makes metal parts with presses, CNC mills and welding, and is the default. `muster_feinkost` packs chilled food with a slicer, thermoformer and metal detector. It has no sensor data, so its telemetry tool is switched off. The same code serves both, and `--company` or the `COMPANY` environment variable picks one.

**Documents (`ask_knowledge`).** BM25 needs no extra model and takes about a millisecond. It copes with STT spellings of alarm codes ("E 204", "E204") and with German compounds. qwen2.5:3b often answered how-to and safety questions from general knowledge instead of calling the tool (7/10 on a Day 4 text check). The Ollama backend therefore runs the document search up front when a question is clearly a how-to or safety question, which brought that check to 10/10.

**General questions and safety.** A question that is not about the plant ("What is torque, actually?") gets a short answer from the model's general knowledge, which starts with "Generally speaking," or "Allgemein gesagt,". Plant facts and procedures always come from the tools and documents. Safety questions are never answered from general knowledge. This rule is enforced in code, not only in the prompt: if a question is about safety and the documents have no matching section, the app answers with a fixed sentence ("I can't find this in the company documents … please ask your shift leader or quality assurance") and the LLM is not called.

## Sentence-level streaming

`pipeline/sentences.py` splits the token stream into sentences without breaking abbreviations, decimals or dates ("z. B.", "Nr. 7", "3.5 bar", "am 3. Dezember"). `pipeline/streaming.py` hands each finished sentence through a queue to a Piper worker thread. On 5 sample files this brought the median time from transcript to first audio down from 3.3 s to 1.3 s ([results/streaming.md](results/streaming.md)).

## Limitations

- **Latency.** The 2.0 s target for first audio (p95) is not reached. The live app needs 5.1 s p50 and 6.5 s p95, and the interpreter 4.0 s / 4.3 s. These would most likely close the gap, in order of expected gain:
  1. Transcribe while the user is still speaking, so only the last second is left at the end of the turn.
  2. Route unambiguous data questions ("Status Linie 3") by rule, without the tool-decision request (~0.65 s).
  3. Play a short spoken acknowledgement while a tool runs.
  4. Use a shorter end-of-speech wait after a complete sentence.
  5. Use a GPU for STT (the GTX 1650's 4 GB is taken by the LLM).
- **Evaluation data.** There is one speaker, who is not a native speaker of either language, one laptop microphone and a quiet room: 60 recordings. Real shop floors are loud, and German WER for native speakers would likely be lower. With 6 interpreter recordings, those numbers are only indicative.
- **German speech recognition** (26% WER for this speaker) is the main source of wrong tool calls. Right tool + arguments from audio is 60% DE against 88% from text.
- **Small model.** qwen2.5:3b often leaves out the ticket priority, sometimes picks `list_alarms` for a status question, and can answer general questions wrongly.
- **Measurement noise.** The laptop was short of RAM (about 0.5 GB free) during the Day 8–11 runs, so STT varied from 2.1 s to 3.5 s p50 between runs on the same files ([latency.md](results/latency.md)).
- **Not production-ready.** It is a single user on localhost, with no authentication and mock plant data. The live app uses push-to-talk only: there is no wake word and no hands-free listening.

## Licences

This project is licensed under the GNU GPL v3.0 (see [LICENSE](LICENSE)), the same licence as its TTS dependency. Code dependencies include Piper TTS (`piper-tts`, GPL-3.0), used unmodified. The voices are `de_DE-thorsten-medium` (CC0) and `en_US-ljspeech-medium` (public domain). Datasets and their licences are listed in [DATASETS.md](DATASETS.md).

## Repo structure

```
pipeline/   vad, stt, llm, tts, interpreter, confirmation, sentence streaming + latency timing
companies/  one folder per company: company.yaml, documents, mock data
functions/  tools, document search, data adapters, company config
server/     live push-to-talk app (FastAPI + WebSocket, one static page)
eval/       test sentences, WER / function accuracy / latency / routes / interpreter evals
results/    reports, raw eval records and charts
scripts/    CLI entry points, recording and chart scripts
```
