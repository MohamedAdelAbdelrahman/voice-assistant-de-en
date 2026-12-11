# External datasets

All free to use. None of them is committed to this repo: `python scripts/fetch_datasets.py` downloads them to `data/external/`, which is git-ignored.

| Dataset | What it is | Licence | Used for | Size here |
|---|---|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) (Google) | Read speech with human transcripts, 102 languages; `de_de` and `en_us` used | CC BY 4.0 | **Day 7:** STT word error rate and language-ID accuracy on real human voices, on a standard benchmark that others publish numbers for. It complements the 60 own shop-floor recordings (domain vocabulary). **Day 11:** DE↔EN sentence pairs for interpreter chrF. FLEURS sentences come from FLoRes (professional translations) and share their `id` across languages, so joining the two `test.tsv` files gives 347 parallel pairs without audio (`--pairs-only` → `data/external/fleurs/pairs_test.jsonl`); `eval/interpreter.py` uses the first 100 in both directions. | 50 clips per language from the `test` split (~74 MB); `--fleurs-n` for more |
| [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601) (UCI) | 10,000 synthetic machine records: air/process temperature, speed, torque, tool wear, five failure modes (tool wear, heat dissipation, power, overstrain, random) | CC BY 4.0 | **Day 6:** sensor values behind `get_machine_telemetry`. `scripts/build_telemetry.py` maps 10 consecutive records (one per minute) onto each of the 12 mock machines, so that machine 4 shows the heat dissipation failure behind alarm E-204 and machine 3 the tool wear behind W-118. The 120 records are committed as `companies/muster_metall/data/telemetry.json` (with their UDIs), so tests and CI don't need the CSV. Warnings use the rules that generated the dataset's failure labels. | 512 KB CSV (22 KB extract committed) |
| [MUSAN](https://www.openslr.org/17) (OpenSLR) | 6 h of noise (plus music and speech) | CC BY 4.0 (per-file licences inside) | **Optional, Day 8:** robustness test that mixes noise into the test clips at 10/5/0 dB SNR and reports WER under noise. Not downloaded by default (11 GB archive). | – |
| [Piper voices](https://huggingface.co/rhasspy/piper-voices) | Pretrained TTS voices | per voice, see each `MODEL_CARD` | **Day 4:** `de_DE-thorsten-medium` (Thorsten-Voice dataset, CC0) and `en_US-ljspeech-medium` (LJ Speech dataset, public domain). `en_US-lessac` was not used: its model card links to the Blizzard 2013 licence instead of stating one. Downloaded on first use to `models/piper/` (git-ignored). | ~63 MB per voice |

## Attribution

- **FLEURS:** Conneau, A. et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech.* arXiv:2205.12446. Licensed CC BY 4.0.
- **AI4I 2020:** Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset.* UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C. Licensed CC BY 4.0.
- **MUSAN** (if used): Snyder, D., Chen, G., Povey, D. (2015). *MUSAN: A Music, Speech, and Noise Corpus.* arXiv:1510.08484.

## Notes

- FLEURS audio is 16 kHz **32-bit float** WAV. `pipeline/stt.py:load_audio` reads it without extra dependencies.
- The FLEURS fetch streams the split's `.tar.gz` and stops after N clips, so it doesn't download the full 570 MB archive.
- FLEURS sentences come from Wikipedia (general vocabulary), while the own test set uses shop-floor vocabulary (machine names, alarm codes). Reporting both separates "how good is STT in general" from "how good is it on our domain".
