"""Split a streamed LLM answer into sentences that can be spoken one at a time.

The LLM yields small text deltas ("Lin", "ie 2 l", "äuft."). ``SentenceSplitter``
buffers them and hands out each sentence as soon as it is complete, so Piper can
start speaking the first sentence while the LLM is still writing the second.

A period does not always end a sentence. These stay intact:
* abbreviations: "z. B.", "d. h.", "Nr. 7", "ca. 5", "e.g.", "approx."
* decimals and times: "3.5 bar", "12.30 Uhr"
* German ordinals and dates: "am 3. Dezember", "der 2. Schritt"
* numbered list items at the start of a line: "1. Maschine stoppen"

To tell "Nr. 7" from "... Linie 7. Sie läuft", the splitter waits for the first
character after the punctuation mark: a sentence only ends before whitespace
followed by an uppercase letter, a digit or a quote, or at the end of the stream.
Line breaks always end a sentence (the LLM sometimes writes lists despite the
prompt), and Markdown markers are removed because Piper would read them out.
"""
from __future__ import annotations

import re
from typing import Iterable, Iterator

# Lowercased, without the trailing period. Single letters cover "z. B.", "d. h.", "u. a.".
# Words that usually end a sentence ("usw.", "etc.", "5 min.") are left out on purpose.
ABBREVIATIONS = {
    # German
    "z", "b", "d", "h", "u", "a", "ä", "bzw", "ca", "ggf", "inkl", "evtl", "vgl", "abt",
    "dr", "zzt", "sog", "bspw", "lt",
    # English
    "e", "g", "eg", "ie", "approx", "vs", "mr", "mrs", "ms", "dept", "fig", "incl",
}
# Only abbreviations when a number follows: "Nr. 7", "No. 3" (but "The answer is no. Line 2 ...").
NUMBER_ABBREVIATIONS = {"nr", "no", "abs", "tel"}
MONTHS_DE = {
    "januar", "jänner", "februar", "märz", "april", "mai", "juni", "juli", "august",
    "september", "oktober", "november", "dezember",
}
_MARKDOWN = re.compile(r"\*\*|__|`|^#+\s*|^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_TERMINATORS = ".!?"
_CLOSERS = "\"'”’»)]"


def clean_for_speech(text: str) -> str:
    """Remove Markdown markers and collapse whitespace."""
    return " ".join(_MARKDOWN.sub("", text).split())


class SentenceSplitter:
    def __init__(self, max_chars: int = 220) -> None:
        # A run-on sentence without a period is cut at the last comma past max_chars,
        # so a long answer cannot hold back the first audio.
        self.max_chars = max_chars
        self.buf = ""

    def feed(self, delta: str) -> list[str]:
        """Add a text delta; return the sentences it completed (possibly none)."""
        self.buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            sentence, self.buf = self.buf[:cut], self.buf[cut:]
            sentence = clean_for_speech(sentence)
            if _speakable(sentence):
                out.append(sentence)
        return out

    def flush(self) -> list[str]:
        """End of stream: return whatever is left as the last sentence."""
        rest, self.buf = clean_for_speech(self.buf), ""
        return [rest] if _speakable(rest) else []

    # ------------------------------------------------------------------
    def _find_cut(self) -> int | None:
        buf = self.buf
        for i, ch in enumerate(buf):
            if ch == "\n":
                return i + 1
            if ch not in _TERMINATORS:
                continue
            # Swallow repeated terminators and closing quotes/brackets: '?!', '...', '."'
            j = i + 1
            while j < len(buf) and (buf[j] in _TERMINATORS or buf[j] in _CLOSERS):
                j += 1
            if j >= len(buf):
                return None  # can't decide yet: wait for the next delta
            if not buf[j].isspace():
                continue  # "3.5", "E-204.x", "z.B."
            k = j
            while k < len(buf) and buf[k] in " \t":
                k += 1
            if k >= len(buf):
                return None  # "Nr. " so far: the next word decides
            nxt = buf[k]
            if nxt == "\n":
                return k + 1
            if ch == "." and re.search(r"\d$", buf[:i]) and re.fullmatch(r"[\wäöüÄÖÜß]*", buf[k:]):
                return None  # "am 3. Dez...": wait until the word after a number is complete
            if ch == "." and not self._period_ends_sentence(buf[:i], buf[k:]):
                continue
            if nxt.isupper() or nxt.isdigit() or nxt in "\"'„“»(":
                return j
            if ch in "!?":
                return j
        return self._run_on_cut()

    def _period_ends_sentence(self, before: str, after: str) -> bool:
        m = re.search(r"(\S+)$", before)
        word = m.group(1) if m else ""
        bare = word.lstrip("\"'„“»(").lower()
        if bare in ABBREVIATIONS or re.fullmatch(r"(?:[a-zäöü]\.)+[a-zäöü]", bare):
            return False  # "ca.", "bzw.", "z.B." written without a space
        if bare in NUMBER_ABBREVIATIONS and after[:1].isdigit():
            return False  # "Nr. 7"
        if bare.isdigit():
            prefix = before[: len(before) - len(word)].rstrip(" \t")
            if prefix == "" or prefix.endswith("\n"):
                return False  # "1. Maschine stoppen" list item
            nxt_word = re.match(r"[\wäöüÄÖÜß]+", after)
            if nxt_word and nxt_word.group(0).lower() in MONTHS_DE:
                return False  # "am 3. Dezember"
        return True

    def _run_on_cut(self) -> int | None:
        if len(self.buf) <= self.max_chars:
            return None
        cut = self.buf.rfind(", ", 0, self.max_chars)
        if cut == -1:
            cut = self.buf.rfind(" ", 0, self.max_chars)
        return cut + 1 if cut > 0 else None


def _speakable(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def split_stream(deltas: Iterable[str], max_chars: int = 220) -> Iterator[str]:
    """Turn an iterable of text deltas into an iterator of sentences."""
    splitter = SentenceSplitter(max_chars)
    for delta in deltas:
        yield from splitter.feed(delta)
    yield from splitter.flush()
