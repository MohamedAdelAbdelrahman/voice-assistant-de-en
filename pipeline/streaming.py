"""Sentence-level streaming from the LLM to Piper.

    LLM deltas ──> SentenceSplitter ──> queue ──> TTS worker thread ──> sink
    (caller thread, producer)                     (consumer: Piper)      (WAV file / speaker)

The LLM keeps writing while Piper speaks the sentences that are already complete,
so the first audio is ready after the first sentence instead of after the whole
answer. Both run at the same time without competing much: the LLM runs in the
Ollama server process (GPU), Piper runs on the CPU.

``speak_whole`` is the Day 4 behaviour (wait for the full answer, then speak it)
with the same timing fields, so the two modes can be compared on the same files.

All times in ``SpokenTurn`` are milliseconds since the call started, i.e. since
the transcript was handed to the LLM.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol

import numpy as np

from pipeline.sentences import SentenceSplitter, clean_for_speech
from pipeline.timing import LatencyLog
from pipeline.tts import Speech, TextToSpeech, save_wav


class AudioSink(Protocol):
    def write(self, speech: Speech) -> None: ...
    def close(self) -> None: ...


class WavSink:
    """Collects the spoken sentences and writes them to one WAV file on close."""

    def __init__(self, path: str | Path, gap_ms: int = 120) -> None:
        self.path = Path(path)
        self.gap_ms = gap_ms  # short pause between sentences, like a speaker breathing
        self.parts: list[Speech] = []

    def write(self, speech: Speech) -> None:
        if self.parts and self.gap_ms:
            gap = np.zeros(int(speech.sample_rate * self.gap_ms / 1000), dtype=np.int16)
            self.parts.append(Speech(gap, speech.sample_rate, speech.language, 0.0))
        self.parts.append(speech)

    def close(self) -> None:
        if self.parts:
            save_wav(self.parts, self.path)


class PlaybackSink:
    """Plays sentences on the default speaker as they arrive (needs ``sounddevice``).

    Playback has its own thread, so Piper can synthesize sentence 2 while sentence 1
    is still playing.
    """

    def __init__(self) -> None:
        import sounddevice  # optional dependency, only for live use

        self._sd = sounddevice
        self._q: queue.Queue[Speech | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def write(self, speech: Speech) -> None:
        self._q.put(speech)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()

    def _run(self) -> None:
        while (speech := self._q.get()) is not None:
            self._sd.play(speech.audio, speech.sample_rate)
            self._sd.wait()


@dataclass
class SpokenTurn:
    text: str = ""
    sentences: list[str] = field(default_factory=list)
    speech: list[Speech] = field(default_factory=list)
    first_token_ms: float | None = None
    first_sentence_ms: float | None = None  # first complete sentence handed to TTS
    first_audio_ms: float | None = None  # first audio ready to play
    llm_done_ms: float | None = None
    total_ms: float = 0.0  # all audio synthesized
    tts_ms: float = 0.0  # sum of synthesis times
    streamed: bool = True

    @property
    def audio_s(self) -> float:
        return round(sum(s.duration_s for s in self.speech), 2)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def speak_stream(
    deltas: Iterable[str],
    language: str,
    tts: TextToSpeech,
    sink: AudioSink | None = None,
    log: LatencyLog | None = None,
    on_delta: Callable[[str], None] | None = None,
    max_chars: int = 220,
) -> SpokenTurn:
    """Speak an LLM answer sentence by sentence while it is still being generated."""
    t0 = time.perf_counter()
    turn = SpokenTurn(streamed=True)
    sentences: queue.Queue[str | None] = queue.Queue()
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            while (sentence := sentences.get()) is not None:
                speech = tts.synthesize(sentence, language)
                turn.tts_ms += speech.ms
                turn.speech.append(speech)
                if turn.first_audio_ms is None:
                    turn.first_audio_ms = _ms(t0)
                    if log:
                        log.mark("first_audio", streamed=True)
                if log:
                    log._write({"stage": "tts_sentence", "ms": speech.ms, "chars": len(sentence),
                                "audio_s": round(speech.duration_s, 2)})
                if sink:
                    sink.write(speech)
        except BaseException as e:  # surfaced in the caller thread below
            errors.append(e)
            while sentences.get() is not None:  # drain so the producer never blocks
                pass

    thread = threading.Thread(target=worker, name="tts-worker", daemon=True)
    thread.start()
    splitter = SentenceSplitter(max_chars)

    def hand_over(parts: list[str]) -> None:
        for s in parts:
            if turn.first_sentence_ms is None:
                turn.first_sentence_ms = _ms(t0)
            turn.sentences.append(s)
            sentences.put(s)

    try:
        for delta in deltas:
            if turn.first_token_ms is None and delta.strip():
                turn.first_token_ms = _ms(t0)
            turn.text += delta
            if on_delta:
                on_delta(delta)
            hand_over(splitter.feed(delta))
        hand_over(splitter.flush())
        turn.llm_done_ms = _ms(t0)
    finally:
        sentences.put(None)
        thread.join()
        if sink:
            sink.close()
    if errors:
        raise errors[0]
    turn.total_ms = _ms(t0)
    if log:
        log._write({"stage": "spoken_turn", "ms": turn.total_ms, "streamed": True,
                    "first_audio_ms": turn.first_audio_ms, "sentences": len(turn.sentences),
                    "audio_s": turn.audio_s})
    return turn


def speak_whole(
    deltas: Iterable[str],
    language: str,
    tts: TextToSpeech,
    sink: AudioSink | None = None,
    log: LatencyLog | None = None,
    on_delta: Callable[[str], None] | None = None,
) -> SpokenTurn:
    """Baseline without streaming: wait for the full answer, then synthesize it in one go."""
    t0 = time.perf_counter()
    turn = SpokenTurn(streamed=False)
    for delta in deltas:
        if turn.first_token_ms is None and delta.strip():
            turn.first_token_ms = _ms(t0)
        turn.text += delta
        if on_delta:
            on_delta(delta)
    turn.llm_done_ms = _ms(t0)
    text = clean_for_speech(turn.text)
    if text:
        turn.first_sentence_ms = turn.llm_done_ms
        speech = tts.synthesize(text, language)
        turn.speech.append(speech)
        turn.sentences.append(text)
        turn.tts_ms = speech.ms
        turn.first_audio_ms = _ms(t0)
        if log:
            log.mark("first_audio", streamed=False)
        if sink:
            sink.write(speech)
    if sink:
        sink.close()
    turn.total_ms = _ms(t0)
    if log:
        log._write({"stage": "spoken_turn", "ms": turn.total_ms, "streamed": False,
                    "first_audio_ms": turn.first_audio_ms, "sentences": len(turn.sentences),
                    "audio_s": turn.audio_s})
    return turn
