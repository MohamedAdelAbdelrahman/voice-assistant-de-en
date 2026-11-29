"""Streaming LLM -> TTS with a fake slow LLM and a fake Piper voice (runs in CI)."""
import threading
import time
import wave

import numpy as np
import pytest

from pipeline.streaming import WavSink, speak_stream, speak_whole
from pipeline.timing import LatencyLog
from pipeline.tts import Speech, TextToSpeech
from tests.test_tts import FakeVoice

ANSWER = ["Linie 2 ", "läuft. ", "Die OEE ", "liegt bei ", "87 Prozent. ", "Keine ", "Alarme."]


def slow_llm(deltas=ANSWER, delay=0.02):
    for d in deltas:
        time.sleep(delay)
        yield d


class RecordingSink:
    def __init__(self):
        self.items, self.closed = [], False

    def write(self, speech):
        self.items.append(speech)

    def close(self):
        self.closed = True


@pytest.fixture
def tts():
    return TextToSpeech(loader=lambda name, d: FakeVoice())


def test_sentences_spoken_in_order(tts):
    sink = RecordingSink()
    turn = speak_stream(slow_llm(), "de", tts, sink)
    assert turn.sentences == ["Linie 2 läuft.", "Die OEE liegt bei 87 Prozent.", "Keine Alarme."]
    assert [c[0] for c in tts.voices["de"].calls] == turn.sentences
    assert len(sink.items) == 3 and sink.closed
    assert turn.text == "".join(ANSWER)


def test_first_audio_before_llm_finishes(tts):
    turn = speak_stream(slow_llm(delay=0.03), "de", tts)
    assert turn.first_token_ms <= turn.first_sentence_ms <= turn.first_audio_ms
    assert turn.first_audio_ms < turn.llm_done_ms <= turn.total_ms


def test_streaming_beats_whole_answer(tts):
    streamed = speak_stream(slow_llm(delay=0.03), "en", tts)
    whole = speak_whole(slow_llm(delay=0.03), "en", tts)
    assert whole.first_audio_ms >= whole.llm_done_ms
    assert streamed.first_audio_ms < whole.first_audio_ms
    assert whole.sentences == ["Linie 2 läuft. Die OEE liegt bei 87 Prozent. Keine Alarme."]


def test_tts_runs_in_worker_thread(tts):
    threads = []
    voice = tts.voices["de"]
    orig = voice.synthesize

    def spy(text, config=None):
        threads.append(threading.current_thread().name)
        return orig(text, config)

    voice.synthesize = spy
    speak_stream(slow_llm(), "de", tts)
    assert threads and all(t == "tts-worker" for t in threads)


def test_marks_logged(tts):
    log = LatencyLog()
    speak_stream(slow_llm(), "de", tts, log=log)
    stages = [r["stage"] for r in log.records]
    assert stages.count("first_audio") == 1
    assert stages.count("tts_sentence") == 3
    assert log.last("spoken_turn")["first_audio_ms"] > 0


def test_tts_error_is_raised_and_does_not_hang(tts):
    def boom(text, config=None):
        raise RuntimeError("piper failed")
        yield  # pragma: no cover

    tts.voices["de"].synthesize = boom
    with pytest.raises(RuntimeError, match="piper failed"):
        speak_stream(slow_llm(delay=0), "de", tts)


def test_empty_answer(tts):
    sink = RecordingSink()
    turn = speak_stream(iter([]), "de", tts, sink)
    assert turn.sentences == [] and turn.first_audio_ms is None and sink.closed
    turn = speak_whole(iter(["  "]), "de", tts, sink)
    assert turn.first_audio_ms is None


def test_on_delta_sees_every_delta(tts):
    seen = []
    speak_stream(slow_llm(delay=0), "de", tts, on_delta=seen.append)
    assert seen == ANSWER


def test_wav_sink_adds_gaps(tmp_path):
    sink = WavSink(tmp_path / "a.wav", gap_ms=100)
    sink.write(Speech(np.ones(1000, dtype=np.int16), 10000, "de", 1.0))
    sink.write(Speech(np.ones(500, dtype=np.int16), 10000, "de", 1.0))
    sink.close()
    with wave.open(str(tmp_path / "a.wav")) as w:
        assert w.getnframes() == 1000 + 1000 + 500  # 100 ms gap at 10 kHz


def test_wav_sink_without_audio_writes_nothing(tmp_path):
    WavSink(tmp_path / "none.wav").close()
    assert not (tmp_path / "none.wav").exists()
