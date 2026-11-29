# Streaming vs. whole-answer TTS: first audio

5 files from `eval/samples`, 3 runs per mode each (median shown), LLM `qwen2.5:3b` via Ollama on a GTX 1650, Piper on CPU. Times are in ms from the moment the transcript is handed to the LLM, so VAD and STT (the same in both modes) are not included.

| File | Lang | LLM first token | First audio, whole | First audio, streamed | Saved | Answer length |
|---|---|---|---|---|---|---|
| de_01_line_status.wav | de | 802 | 5079 | 1277 | 3803 | 24.4 s |
| en_01_line_status.wav | en | 679 | 2488 | 981 | 1508 | 10.2 s |
| de_02_ticket.wav | de | 1538 | 2976 | 2377 | 599 | 6.7 s |
| en_02_ticket.wav | en | 1258 | 3597 | 1775 | 1822 | 15.8 s |
| de_03_alarms.wav | de | 711 | 3297 | 1193 | 2104 | 11.3 s |
| **Median** | | | **3297** | **1277** | **2020** | |

First sentence spoken in streaming mode (first run):

- de_01_line_status.wav: "Linie 2 ist in degradiertem Zustand."
- en_01_line_status.wav: "Line 4 is running."
- de_02_ticket.wav: "Ein Wartungsticket wurde erfolgreich erstellt (Ticket-ID: T-0043)."
- en_02_ticket.wav: "A maintenance ticket has been created for machine 7."
- de_03_alarms.wav: "Auf Linie 3 sind derzeit drei Alarme aktiv:"
