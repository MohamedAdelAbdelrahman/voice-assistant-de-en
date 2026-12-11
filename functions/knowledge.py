"""``ask_knowledge``: keyword search (BM25) over a company's own documents.

Every ``.md``, ``.txt`` and ``.pdf`` in the company's document folder is split into
sections and indexed once at startup; every hit is returned with its source
(``file#section``) so the answer can cite it.

How files are split:

* Markdown: one section per ``##`` heading (``#`` if the file has no ``##``). A
  heading ``## [E-204] Title`` gives the section the ID ``E-204``; other headings
  get an ID made from the title (``allergen-changeover``). A ``Keywords:`` or
  ``Stichwörter:`` line adds search words that are not read out.
* Text: a short line on its own (blank lines around it), or a short line ending in
  ':' at the start of a block, is a section title; the text below it is the section.
* PDF: one section per page (text extracted with ``pypdf``), titled by its first line.

Languages: ``name.de.md`` and ``name.en.md`` are one document in two languages.
Sections with the same ID are indexed together, so a German question finds the
section through English words too, and the text comes back in the requested
language. A file without a language suffix is indexed in the language it is
written in and returned as it is; the LLM answers in the user's language.

Why BM25 and not embeddings: it is free, needs no extra model in RAM/VRAM next
to Whisper and the LLM, runs in about a millisecond, and company document sets
for one plant are small. The search handles what STT actually produces:

* alarm codes in any spelling ("E-204", "E204", "e 2 0 4") match the section ID directly;
* German compounds the documents don't contain ("Spindelüberhitzung") are split
  into known words;
* a light suffix stemmer folds plural/case endings ("Filter"/"Filters", "Druck"/"Drucks").
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LANGS = ("de", "en")
DOC_SUFFIXES = (".md", ".txt", ".pdf")
MAX_TEXT_CHARS = 900  # per returned section: the LLM reads every token before it speaks

STOPWORDS = set("""
a an and are as at be by can do does for from has have how i if in is it me my of on or
should so that the this to was we what when where which who why will with you your
about after before do does please tell
aber als am an auch auf aus bei bin bis da das dass dem den der des die du ein eine
einem einen einer es für hat ich ihr im in ist ja kann mich mir mit muss nach nicht noch
oder soll und uns von vor was wenn wer wie wir wo zu zum zur bitte mal sag
""".split())
# STT often writes "Maschine 4"/"Linie 2" in questions; those words match everything.
STOPWORDS |= {"machine", "maschine", "line", "linie", "alarm", "alarms", "alarme", "code", "bedeutet", "mean", "means"}

_CODE_RE = re.compile(r"\b([ewi])[\s\-]*(\d)[\s\-]*(\d)[\s\-]*(\d)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9äöüß]+(?:-[a-z0-9äöüß]+)*")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ID_TITLE_RE = re.compile(r"^\[([A-Za-z0-9\-_.]+)\]\s*(.*)$")
_KEYWORDS_RE = re.compile(r"^(Keywords|Stichwörter|Stichworte):\s*(.*)$", re.IGNORECASE)
_SUFFIXES = ("ungen", "ung", "ern", "en", "er", "es", "e", "s", "n")


def normalize_codes(text: str) -> str:
    """'E 204', 'e-2-0-4', 'E204' -> 'E-204'."""
    return _CODE_RE.sub(lambda m: f"{m[1].upper()}-{m[2]}{m[3]}{m[4]}", text)


def _stem(tok: str) -> str:
    if len(tok) <= 4 or any(c.isdigit() for c in tok):
        return tok
    for suf in _SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    return tok


def tokenize(text: str) -> list[str]:
    text = normalize_codes(text).lower().replace("ß", "ss")
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        parts = [tok] if re.fullmatch(r"[ewi]-\d{3}", tok) else [tok, *tok.split("-")] if "-" in tok else [tok]
        out.extend(_stem(p) for p in parts if p not in STOPWORDS and len(p) > 1)
    return out


def slug(title: str) -> str:
    t = title.lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-") or "section"


# --- parsing ---------------------------------------------------------------
@dataclass
class RawSection:
    """One section of one file, before languages are paired."""
    id: str
    title: str
    text: str
    keywords: str = ""


def _finish(title: str, body: list[str]) -> RawSection | None:
    keywords, lines = "", []
    for line in body:
        if k := _KEYWORDS_RE.match(line):
            keywords = k[2].strip()
        elif line.strip():
            lines.append(line.strip())
    text = " ".join(lines).strip()
    if not text:
        return None
    if m := _ID_TITLE_RE.match(title):
        return RawSection(m[1], (m[2] or m[1]).strip(), text, keywords)
    return RawSection(slug(title), title.strip(), text, keywords)


def parse_markdown(content: str, fallback_title: str) -> list[RawSection]:
    lines = content.splitlines()
    levels = [len(m[1]) for line in lines if (m := _HEADING_RE.match(line))]
    split_at = 2 if any(lv >= 2 for lv in levels) else 1
    sections: list[RawSection] = []
    title: str | None = None if levels else fallback_title
    body: list[str] = []
    for line in lines:
        m = _HEADING_RE.match(line)
        if m and len(m[1]) >= split_at:
            if title is not None and (s := _finish(title, body)):
                sections.append(s)
            title, body = m[2], []
        elif m:
            continue  # document title (# heading above the sections): not a section
        elif title is not None:
            body.append(line)
    if title is not None and (s := _finish(title, body)):
        sections.append(s)
    return sections


def _is_title(block: list[str]) -> bool:
    """A line on its own, or a first line ending in ':' (wrapped paragraphs are neither)."""
    line = block[0].strip()
    if not 0 < len(line) <= 60 or _KEYWORDS_RE.match(line):
        return False
    return line.endswith(":") if len(block) > 1 else not line.endswith((".", ",", ";", "!", "?"))


def parse_text(content: str, fallback_title: str) -> list[RawSection]:
    blocks = [b.strip().splitlines() for b in re.split(r"\n\s*\n", content.replace("\r\n", "\n")) if b.strip()]
    sections: list[RawSection] = []
    title, body = fallback_title, []
    for block in blocks:
        if _is_title(block):
            if s := _finish(title, body):
                sections.append(s)
            title, body = block[0].strip().rstrip(":"), block[1:]
        else:
            body += block
    if s := _finish(title, body):
        sections.append(s)
    return sections


def parse_pdf(path: Path) -> list[RawSection]:
    from pypdf import PdfReader  # only needed when a company has PDFs

    sections = []
    for no, page in enumerate(PdfReader(str(path)).pages, start=1):
        lines = [ln.strip() for ln in (page.extract_text() or "").splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        sections.append(RawSection(f"page-{no}", lines[0], " ".join(lines[1:])))
    return sections


def parse_file(path: Path) -> list[RawSection]:
    fallback = path.name.split(".")[0].replace("_", " ").replace("-", " ").capitalize()
    if path.suffix == ".pdf":
        sections = parse_pdf(path)
    else:
        content = path.read_text(encoding="utf-8")
        sections = parse_markdown(content, fallback) if path.suffix == ".md" else parse_text(content, fallback)
    seen: Counter[str] = Counter()
    for s in sections:  # IDs must be unique within a file: they are the citation anchor
        seen[s.id] += 1
        if seen[s.id] > 1:
            s.id = f"{s.id}-{seen[s.id]}"
    return sections


def split_name(path: Path) -> tuple[str, str | None]:
    """'handbook.de.md' -> ('handbook', 'de'); 'sop.txt' -> ('sop', None)."""
    parts = path.name.split(".")
    if len(parts) >= 3 and parts[-2] in LANGS:
        return ".".join(parts[:-2]), parts[-2]
    return ".".join(parts[:-1]), None


# --- index -----------------------------------------------------------------
@dataclass
class Section:
    id: str
    doc: str
    files: dict[str, str] = field(default_factory=dict)  # language -> file name
    title: dict[str, str] = field(default_factory=dict)
    text: dict[str, str] = field(default_factory=dict)
    keywords: dict[str, str] = field(default_factory=dict)

    def language_for(self, lang: str) -> str:
        return lang if lang in self.text else next(iter(self.text))


def load_sections(directory: Path) -> list[Section]:
    """All sections of all documents in ``directory`` (recursively), languages paired by ID."""
    files = sorted(p for p in Path(directory).rglob("*") if p.is_file() and p.suffix.lower() in DOC_SUFFIXES)
    merged: dict[tuple[str, str], Section] = {}
    for path in files:
        rel = path.relative_to(directory).as_posix()
        stem, lang = split_name(path)
        raw = parse_file(path)
        if lang is None:
            lang = guess_language(" ".join(s.text for s in raw[:20]))
        doc = str(Path(rel).parent / stem) if "/" in rel else stem
        for s in raw:
            sec = merged.setdefault((doc, s.id), Section(id=s.id, doc=doc))
            if lang in sec.text:  # same doc, same language twice (e.g. sop.md and sop.txt)
                sec = merged.setdefault((rel, s.id), Section(id=s.id, doc=rel))
            sec.files[lang], sec.title[lang], sec.text[lang], sec.keywords[lang] = rel, s.title, s.text, s.keywords
    return list(merged.values())


class KnowledgeBase:
    """BM25 (Okapi, k1=1.5, b=0.75) over the sections of a company's documents."""

    def __init__(self, sections: list[Section] | Path | str, k1: float = 1.5, b: float = 0.75) -> None:
        if isinstance(sections, (str, Path)):
            sections = load_sections(Path(sections))
        self.sections = sections
        self.k1, self.b = k1, b
        self.docs: list[Counter[str]] = []
        for s in self.sections:
            # ID, title and keywords count twice: they say what the section is about.
            parts = [s.id] * 2 + [s.doc.replace("_", " ")]
            for lang in s.text:
                parts += [s.title[lang]] * 2 + [s.keywords[lang]] * 2 + [s.text[lang]]
            self.docs.append(Counter(tokenize(" ".join(parts))))
        self.avgdl = sum(sum(d.values()) for d in self.docs) / max(len(self.docs), 1)
        df = Counter(tok for d in self.docs for tok in d)
        n = len(self.docs)
        self.idf = {tok: math.log(1 + (n - f + 0.5) / (f + 0.5)) for tok, f in df.items()}
        self.vocab = set(self.idf)

    @property
    def documents(self) -> dict[str, int]:
        """File name -> number of sections (for the UI and the README)."""
        out: dict[str, int] = defaultdict(int)
        for s in self.sections:
            for f in s.files.values():
                out[f] += 1
        return dict(sorted(out.items()))

    def _expand(self, tokens: list[str]) -> list[str]:
        """Split unknown German compounds into two known words ("spindelueberhitzung")."""
        out: list[str] = []
        for tok in tokens:
            if tok in self.vocab or len(tok) < 8:
                out.append(tok)
                continue
            split = None
            for i in range(4, len(tok) - 3):
                head, tail = tok[:i], tok[i:]
                for h in (head, head[:-1] if head.endswith("s") else None):  # Fugen-s
                    if h and _stem(h) in self.vocab and _stem(tail) in self.vocab:
                        split = [_stem(h), _stem(tail)]
                        break
                if split:
                    break
            out.extend(split or [tok])
        return out

    def scores(self, question: str) -> list[float]:
        q = self._expand(tokenize(question))
        result = []
        for d in self.docs:
            dl = sum(d.values())
            s = 0.0
            for tok in q:
                f = d.get(tok, 0)
                if f:
                    s += self.idf[tok] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            result.append(s)
        return result

    def search(self, question: str, language: str | None = None, top_k: int = 2) -> dict[str, Any]:
        question = (question or "").strip()
        if len(question) < 2:
            return {"error": "'question' must be a short text"}
        lang = language if language in LANGS else guess_language(question)

        codes = {f"{m[1].upper()}-{m[2]}{m[3]}{m[4]}" for m in _CODE_RE.finditer(question)}
        scored = sorted(
            ((s + (100.0 if sec.id in codes else 0.0), sec) for s, sec in zip(self.scores(question), self.sections)),
            key=lambda x: x[0], reverse=True,
        )
        best = scored[0][0] if scored else 0.0
        if best <= 0:
            unknown = sorted(codes - {s.id for s in self.sections})
            return {
                "found": False,
                "note": (f"The company documents have no section for {', '.join(unknown)}." if unknown
                         else "The company documents have no section that matches this question."),
            }
        # Keep the second hit only if it is nearly as relevant: less text = faster answer.
        hits = [sec for s, sec in scored[:top_k] if s > 0 and s >= 0.6 * best]
        out = []
        for sec in hits:
            sl = sec.language_for(lang)
            text = sec.text[sl]
            if len(text) > MAX_TEXT_CHARS:
                text = text[:MAX_TEXT_CHARS].rsplit(" ", 1)[0] + " …"
            hit = {"source": f"{sec.files[sl]}#{sec.id}", "title": sec.title[sl], "text": text}
            if sl != lang:
                hit["text_language"] = sl  # the LLM translates while answering
            out.append(hit)
        return {"found": True, "language": lang, "sections": out}


_DE_HINTS = set("der die das und ist wie was ich nicht mit für bei wenn muss soll bedeutet wen".split())
_EN_HINTS = set("the and is how what i not with for at when must should does mean who".split())


def guess_language(text: str) -> str:
    words = re.findall(r"[a-zäöüß]+", text.lower())
    if any(c in text.lower() for c in "äöüß"):
        return "de"
    de = sum(w in _DE_HINTS for w in words)
    en = sum(w in _EN_HINTS for w in words)
    return "de" if de > en else "en"


# Phrasings that ask for a procedure, an explanation or a safety rule, never for live
# plant data. A 3B model often answers these from general knowledge instead of calling
# ask_knowledge, so the Ollama backend runs the search up front when one matches.
_KNOWLEDGE_INTENT_RE = re.compile(
    r"\bhow (do|can|should|must) (i|we|you)\b|\bwhat (do|should|must) (i|we) (have to )?do\b"
    r"|\bwhat does .{0,30}\bmean\b|\bbefore (i|we|you) (open|start|touch|reach|work)"
    r"|\bwho (do|should|can) (i|we) call\b|\bsafety\b|\bprotective\b|\breset\b"
    # any verb: speech recognition writes colloquial or misheard forms ("Wie wechsel ich",
    # "Wie sitze ich den Not-Aus zurück"), so a fixed verb list missed them (Day 11 audio eval)
    r"|\bwie \w+ (ich|man)\b"
    r"|\bwas (muss|soll|kann) (ich|man)\b|\bwas bedeutet\b|\bbevor ich\b"
    r"|\bwen (rufe|muss|soll|kann)\b|\bsicherheit|\bschutzausr\w*|\bzurücksetzen\b",
    re.IGNORECASE,
)

# Questions about health and safety. These are never answered from the model's general
# knowledge: either the company documents cover them, or the assistant says it doesn't know.
_SAFETY_RE = re.compile(
    r"\bsafe(ty|ly)?\b|\block-?out\b|\bloto\b|\bppe\b|\bprotective\b|\binjur|\bhurt\b|\bfirst aid\b"
    r"|\bfire\b|\bburn|\bchemical|\bhazard|\bdanger|\bemergency\b|\baccident|\bevacuat|\ballerg"
    r"|sicherheit|\bsicher\b|absperr|\bpsa\b|schutzausrüstung|schutzbrille|verletz|erste hilfe|\bbrand"
    r"|verbrenn|\bfeuer|chemikal|gefahr|gefährlich|not-?aus|notfall|unfall|evakuier|allergen",
    re.IGNORECASE,
)


def knowledge_intent(text: str) -> bool:
    """True if the question is clearly a how-to / meaning / safety question for the documents."""
    return bool(_KNOWLEDGE_INTENT_RE.search(text or ""))


def safety_intent(text: str) -> bool:
    """True if the question is about health and safety."""
    return bool(_SAFETY_RE.search(text or ""))
