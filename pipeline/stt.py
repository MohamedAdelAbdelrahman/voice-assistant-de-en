"""Speech-to-text with faster-whisper, restricted to German and English.

The model is loaded once (constructor) and warmed up, never per request.
"""
from __future__ import annotations

import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel, decode_audio
from faster_whisper.audio import pad_or_trim

SAMPLE_RATE = 16_000


@dataclass
class Transcript:
    text: str
    language: str
    language_prob: float
    audio_s: float
    segments: list[dict] = field(default_factory=list)


def load_audio(path: str | Path) -> np.ndarray:
    """Load an audio file as 16 kHz mono float32.

    PCM WAV is read with the stdlib (fast, no PyAV dependency); other formats
    fall back to faster-whisper's PyAV decoder.
    """
    path = Path(path)
    if path.suffix.lower() != ".wav":
        return decode_audio(str(path), sampling_rate=SAMPLE_RATE)

    try:
        with wave.open(str(path), "rb") as w:
            sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width != 2:
            raise ValueError(f"{path.name}: only 16-bit PCM WAV supported, got {8 * width}-bit")
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except wave.Error:
        # stdlib wave rejects IEEE-float WAV (format 3), which FLEURS uses
        audio, sr, ch = _read_float_wav(path)

    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE:
        n_out = int(round(len(audio) * SAMPLE_RATE / sr))
        audio = np.interp(
            np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio
        ).astype(np.float32)
    return audio


def _read_float_wav(path: Path) -> tuple[np.ndarray, int, int]:
    """Minimal RIFF parser for 32-bit IEEE-float WAV. Returns (samples, rate, channels)."""
    data = path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path.name}: not a WAV file")
    pos, fmt, samples = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], int.from_bytes(data[pos + 4 : pos + 8], "little")
        body = data[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, sr = (int.from_bytes(body[0:2], "little"), int.from_bytes(body[2:4], "little"),
                           int.from_bytes(body[4:8], "little"))
            bits = int.from_bytes(body[14:16], "little")
            if tag == 0xFFFE and len(body) >= 26:  # WAVE_FORMAT_EXTENSIBLE: real tag in sub-format
                tag = int.from_bytes(body[24:26], "little")
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            samples = body
        pos += 8 + size + (size & 1)
    if fmt is None or samples is None:
        raise ValueError(f"{path.name}: missing fmt or data chunk")
    tag, ch, sr, bits = fmt
    if tag != 3 or bits != 32:
        raise ValueError(f"{path.name}: unsupported WAV format tag={tag} bits={bits}")
    return np.frombuffer(samples, dtype="<f4").astype(np.float32), sr, ch


# Whisper's default (no longer ours): re-decode at rising temperatures when the output looks like a
# loop (compression ratio) or has a low log probability. On short, noisy shop-floor
# questions that can mean six beam searches for one fragment. Since Day 8 only
# temperature 0 is used: same WER on the test recordings, no 20 s outliers.
DEFAULT_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

# Whisper leans to English: on the Day 7 recordings (non-native speaker) 10 of 30
# German sentences came out as English, with p(de) / p(en) between 0.008 and 0.27,
# while no English sentence went above 0.001. Weighting German by 300 puts the
# decision at p(de) / p(en) = 1/300. Tuned on those 60 files (one speaker): check it
# on new voices, and set {} for a plant where both languages are equally common.
DEFAULT_LANGUAGE_WEIGHTS = {"de": 300.0}

# Plant vocabulary as Whisper's initial prompt, per language. Against the Day 7
# mishearings ("Licket", "Linear", "Piket", "Wartungsspecket"): German WER 31% → 27%,
# English 12% → 9% on the test recordings. Day 10 moves this into the company config.
DEFAULT_PROMPTS = {
    "de": "Linie 3, Maschine 7, Ticket, Wartungsticket, Alarm, Priorität hoch, Spindel, Werkzeugverschleiß, Not-Aus.",
    "en": "Line 3, machine 7, ticket, maintenance ticket, alarm, high priority, spindle, tool wear, emergency stop.",
}


class _CachedEncoderWhisper(WhisperModel):
    """WhisperModel that remembers the last encoder output.

    The encoder (a full 30 s window, ~1.5 s for ``small`` on this CPU) is most of the
    STT time. Language detection and transcription both encode the same window, so
    with this cache an utterance is encoded once instead of twice.
    """

    _cache_key: np.ndarray | None = None
    _cache_out = None

    def encode(self, features: np.ndarray):
        key = features if features.ndim == 3 else features[None]
        if self._cache_key is not None and self._cache_key.shape == key.shape and np.array_equal(self._cache_key, key):
            return self._cache_out
        out = super().encode(features)
        self._cache_key, self._cache_out = key.copy(), out
        return out


class SpeechToText:
    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        languages: tuple[str, ...] = ("de", "en"),
        beam_size: int = 5,
        initial_prompt: str | dict[str, str] | None = DEFAULT_PROMPTS,
        temperatures: tuple[float, ...] = (0.0,),
        cpu_threads: int = 0,
        language_weights: dict[str, float] | None = None,
    ) -> None:
        self.model = _CachedEncoderWhisper(model_size, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
        self.model_size = model_size
        self.languages = languages
        self.beam_size = beam_size
        # One prompt for all languages, or one per language ({"de": ..., "en": ...}).
        self.initial_prompt = initial_prompt
        self.temperatures = tuple(temperatures)
        self.language_weights = DEFAULT_LANGUAGE_WEIGHTS if language_weights is None else language_weights

    def warmup(self) -> None:
        """Run one dummy pass so the first real request isn't slowed by lazy init."""
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")

    def detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        """Most likely allowed language and its probability, from one detection pass.

        Whisper knows ~100 languages; on the shop floor only DE/EN are accepted, so the
        choice is made from the (weighted) probabilities of those two, never by
        re-transcribing. The returned probability is Whisper's, unweighted.
        """
        # Encode exactly the window transcribe() will encode first (it drops the last
        # feature frame), so the encoder cache turns its encode into a lookup.
        fe = self.model.feature_extractor
        features = fe(audio)
        first = pad_or_trim(features[:, : min(fe.nb_max_frames, features.shape[-1] - 1)])
        results = self.model.model.detect_language(self.model.encode(first))[0]
        all_probs = [(token[2:-2], prob) for token, prob in results]
        probs = dict(all_probs)
        best = max(self.languages, key=lambda lang: probs.get(lang, 0.0) * self.language_weights.get(lang, 1.0))
        return best, float(probs.get(best, 0.0))

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> Transcript:
        if language is None:
            language, prob = self.detect_language(audio)
        else:
            prob = 1.0
        text, segs = self._run(audio, language)
        return Transcript(
            text=text,
            language=language,
            language_prob=round(prob, 3),
            audio_s=round(len(audio) / SAMPLE_RATE, 2),
            segments=segs,
        )

    def _prompt(self, language: str) -> str | None:
        if isinstance(self.initial_prompt, dict):
            return self.initial_prompt.get(language)
        return self.initial_prompt

    def _run(self, audio: np.ndarray, language: str):
        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=self.beam_size,
            initial_prompt=self._prompt(language),
            temperature=list(self.temperatures),
            condition_on_previous_text=False,
        )
        segs = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
        text = " ".join(s["text"] for s in segs).strip()
        return text, segs
