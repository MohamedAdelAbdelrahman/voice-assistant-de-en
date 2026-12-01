# Streaming vs. whole-answer TTS: first audio

5 files from `eval/samples`, 3 runs per mode each (median shown), LLM `qwen2.5:3b` via Ollama on a GTX 1650, Piper on CPU. Times are in ms from the moment the transcript is handed to the LLM, so VAD and STT (the same in both modes) are not included.

| File | Lang | LLM first token | First audio, whole | First audio, streamed | Saved | Answer length |
|---|---|---|---|---|---|---|
| de_01_line_status.wav | de | 700 | 4046 | 1175 | 2872 | 21.5 s |
| en_01_line_status.wav | en | 760 | 2277 | 1044 | 1233 | 9.7 s |
| de_02_ticket.wav | de | 1193 | 2764 | 2332 | 432 | 8.2 s |
| en_02_ticket.wav | en | 1100 | 3586 | 1744 | 1843 | 16.1 s |
| de_03_alarms.wav | de | 687 | 2682 | 1146 | 1536 | 11.2 s |
| **Median** | | | **2764** | **1175** | **1589** | |

First sentence spoken in streaming mode (first run):

- de_01_line_status.wav: "Linie 2 ist in degradiertem Zustand."
- en_01_line_status.wav: "Line 4 is running."
- de_02_ticket.wav: "Ein Wartungsticket wurde erfolgreich erstellt (Ticket-ID: T-0043)."
- en_02_ticket.wav: "A maintenance ticket has been created for machine 7."
- de_03_alarms.wav: "Auf Linie 3 sind aktuell drei Alarme aktiv:"
