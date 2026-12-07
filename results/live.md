# Live push-to-talk app: latency (Day 9)

`python -m server.app` serves the app; `scripts/live_client.py` drives it over the same WebSocket as the browser. It sends each recording like a push-to-talk utterance, with the button released at the end of the file. The clock starts when the audio arrives at the server, so it includes VAD trim, STT, the LLM with its tool round and the first spoken sentence. It does not include network or browser playback start, which is negligible on localhost.

Run: 40 recordings, one run each (DE + EN × 5 line status, 5 alarm, 5 telemetry and 5 handbook questions), a new conversation per file, plus the 6 interpreter sentences in interpreter mode. All models were loaded and warmed up once at server start. Same laptop as Day 8 (CPU STT, GTX 1650 for qwen2.5:3b), with about 0.5 GB of free RAM.

| | p50 | p95 | max |
|---|---|---|---|
| STT | 2.99 s | 3.28 s | 3.33 s |
| LLM first token (from release) | 4.71 s | 6.15 s | 7.00 s |
| **First audio (from release)** | **5.14 s** | **6.52 s** | 8.79 s |
| Interpreter: first audio | 3.98 s | 4.33 s | 4.37 s |

| First audio p50 / p95 | DE | EN |
|---|---|---|
| Assistant | 5.03 s / 6.24 s | 5.25 s / 6.52 s |
| Interpreter (into the other language) | 4.20 s / 4.35 s | 3.85 s / 3.91 s |

**Compared with Day 8** (hands-free pipeline, first audio p50 6.9 s / p95 8.7 s): push-to-talk ends the turn when the button is released, so the 1.0 s end-of-speech wait is gone. The rest of the gain comes from STT running faster in this session (3.0 s instead of 3.5 s p50, see the RAM note in [latency.md](latency.md)). The question sets differ a little: Day 8 also included the ticket questions, which are answered differently now (see below).

**Ticket questions:** the LLM's `create_ticket` call ends the turn. The app speaks a fixed confirmation sentence instead of a second LLM round, so first audio for a ticket request is ~4.6–5.5 s. A spoken "ja" or "yes" is handled without the LLM: first audio 2.7–2.9 s, nearly all of it STT.

**The target (p95 ≤ 2.0 s) is still not reached.** STT (~3 s for any utterance length, because Whisper always encodes a 30 s window) plus the LLM tool round (~2 s) already add up to 5 s. The architecture changes listed in [latency.md](latency.md) are still open.

## Mode switch: Ollama reloads the model when `num_ctx` changes

The first interpreter version sent `num_ctx=1024` (the assistant uses 3072). Ollama then reloaded the model on every switch between the two, and the first translation took 11.7 s to its first token. With the same `num_ctx` for both, the first token comes 0.3–0.9 s after STT. The interpreter's own system prompt still invalidates the cached assistant prompt prefix, so the first assistant turn after a mode switch re-reads it.

## What the run showed besides latency

- Confirmation works by voice and by button: "Ja, bitte" and "Yes" create the ticket, "Nein" cancels it, and a new question drops the open ticket without creating it. Reading the description back shows STT errors before they are saved ("der Trockenoffen heißt nicht mehr" for "der Trockenofen heizt nicht mehr"), so the user can say no and repeat.
- A short "Yes." was detected as German, because of the ×300 German weight from Day 8. This doesn't matter here: the yes/no words are matched in both languages, and the reply uses the language of the original request.
- Interpreter quality is weak on STT errors and plant words ("Spindel ist überhitzt" was heard as "Bischbendel ist oberhetzt"; "cover" → "Schublade"). The company glossary and the chrF evaluation are on Day 11.
