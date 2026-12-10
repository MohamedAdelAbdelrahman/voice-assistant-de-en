# Routes: tool, document, general, safety refusal (Day 10)

Text check with the real model (`python -m eval.routes`): each assistant-mode question is sent as its reference text with the correct language, so STT is left out. qwen2.5:3b via Ollama on a GTX 1650, one run per question. A deferred ticket counts as the `tool` route. Raw rows: `results/routes_<company>.jsonl` (not committed).

## Muster Metallbau (eval/dataset.jsonl, 54 assistant-mode questions)

| Expected route | Questions | Right route | Marker (general) | Function + args (tool) |
|---|---|---|---|---|
| tool | 38 | 38/38 |  | 34/38 |
| document | 10 | 10/10 |  | 10/10 |
| general | 6 | 4/6 | 4/4 |  |
| **all** | 54 | **52/54 (96%)** | | |

- Function + arguments over the tool and document questions: 44/48 (92%), the same as the Day 8 text run. The four misses were there before: two `list_alarms` calls with a different filter than expected (de_03, de_09) and two English tickets without the expected priority (en_11, en_12).
- The two wrong routes are the out-of-scope requests ("Order me a new pair of safety gloves", "Bestell mir bitte neue Arbeitshandschuhe"). The model looks them up in the handbook and talks about the PPE section instead of saying it can't order anything. This is harmless (nothing is ordered) but it is not the intended answer.
- **General-answer marker.** With the rule only in the system prompt, the marker was 0/4: the answers were fine but unmarked. Repeating the rule in the reply-language note right before the model writes brought it to 4/4. In that run, two document answers started with the marker too, including "Allgemein gesagt" in front of the lockout procedure. Both had used the up-front document search, so the marker rule is now left out when a document was found first. After that change, no answer with a lookup carries the marker.

## Muster Feinkost (eval/routes_feinkost.jsonl, 14 questions)

| Expected route | Questions | Right route | Marker (general) | Function + args (tool) |
|---|---|---|---|---|
| tool | 5 | 5/5 |  | 5/5 |
| document | 5 | 5/5 |  | 5/5 |
| general | 2 | 2/2 | 2/2 |  |
| safety_refusal | 2 | 2/2 |  |  |
| **all** | 14 | **14/14 (100%)** | | |

Same code, different `company.yaml`, data and documents. The document answers come from all three formats: Markdown (E-710, slicer blade, glass breakage), the German-only text SOP (allergen cleaning) and the English PDF (allergens in the potato salad, answered in English). The safety questions the documents don't cover (fire in the hall, touching a forklift battery) get the fixed reply without an LLM call: 0.5 s to first audio in the live app.

## Known limits

- The safety guard only applies when the search finds **nothing**. BM25 also returns weak one-word matches ("charge" matches the German "Charge" = batch), and a score threshold does not separate them: a real lockout hit scored 2.2, junk hits 2.8–4.2. For those, the prompt rule "answer only from the returned document text" has to hold.
- Document text in only one language is translated by the 3B model while it answers, so the wording can drift from the document. For safety documents, both languages should be written out (`name.de.md` + `name.en.md`).
- Answers still contain line breaks and dash lists sometimes, despite the prompt (alarm lists). Piper reads them, but they sound choppy.
