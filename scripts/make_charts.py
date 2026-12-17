"""Draw the latency charts for the README from the raw eval runs (stdlib + numpy, no plotting library).

Writes, for a light and a dark theme each:
    results/chart_parts.svg        where the time to first audio goes (median per part), per version
    results/chart_first_audio.svg  first audio p50 and p95 per version, against the 2.0 s target

Usage:
    python scripts/make_charts.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.latency import percentile, summarize  # noqa: E402

RESULTS = ROOT / "results"
TARGET_S = 2.0

# Hands-free runs from the end of speech (python -m eval.latency), and the live app from button release.
EVAL_RUNS = [
    ("Day 7 · baseline", "eval_raw.jsonl"),
    ("Day 8 · optimized", "eval_day8_raw.jsonl"),
    ("Day 11 · final", "eval_day11_raw.jsonl"),
]
LIVE_RUN = ("Day 9 · live push-to-talk", "live_day9_raw.jsonl")

THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600"],
        "on_series": ["#ffffff", "#ffffff", "#ffffff", "#0b0b0b"],
        "target": "#dc3c3d",
    },
    "dark": {
        "surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05"],
        "on_series": ["#ffffff", "#ffffff", "#ffffff", "#0b0b0b"],
        "target": "#eb6263",
    },
}
PARTS = ["End-of-speech wait", "STT (incl. VAD trim)", "LLM to first token (incl. tool round)",
         "First sentence synthesized"]
FONT = 'system-ui, -apple-system, &quot;Segoe UI&quot;, sans-serif'


def _load(name: str) -> list[dict[str, Any]]:
    with open(RESULTS / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collect() -> tuple[list[tuple[str, list[float]]], list[tuple[str, float, float, int]]]:
    """Median parts per version, and (label, p50, p95, n) of first audio per version, in seconds."""
    parts: list[tuple[str, list[float]]] = []
    spread: list[tuple[str, float, float, int]] = []
    interp: list[tuple[str, float, float, int]] = []
    live_label, live_file = LIVE_RUN
    for label, name in EVAL_RUNS[:2] + [LIVE_RUN] + EVAL_RUNS[2:]:
        rows = _load(name)
        if name == live_file:
            a = [r for r in rows if r["mode"] == "assistant" and not r.get("error")]
            parts.append((label, [0.0,
                                  statistics.median(r["stt_ms"] for r in a) / 1000,
                                  statistics.median(r["first_token_ms"] - r["stt_ms"] for r in a) / 1000,
                                  statistics.median(r["first_audio_ms"] - r["first_token_ms"] for r in a) / 1000]))
            fa = [r["first_audio_ms"] for r in a]
            spread.append((label, percentile(fa, 50) / 1000, percentile(fa, 95) / 1000, len(fa)))
            it = [r["first_audio_ms"] for r in rows if r["mode"] == "interpreter" and not r.get("error")]
            interp.append(("Day 9 · live, interpreter", percentile(it, 50) / 1000, percentile(it, 95) / 1000, len(it)))
            continue
        a = [r for r in rows if r.get("kind") == "audio" and r.get("first_audio_ms") is not None
             and r.get("route") != "interpreter"]
        parts.append((label, [statistics.median(r["eos_wait_ms"] for r in a) / 1000,
                              statistics.median(r["vad_ms"] + r["stt_ms"] for r in a) / 1000,
                              statistics.median(r["first_token_ms"] for r in a) / 1000,
                              statistics.median(r["first_audio_ms"] - r["first_token_ms"] for r in a) / 1000]))
        lat = summarize(rows)
        f = lat["all"]["first_audio"]
        spread.append((label, f["p50"] / 1000, f["p95"] / 1000, f["n"]))
        if "interpreter" in lat and "first_audio" in lat["interpreter"]:
            f = lat["interpreter"]["first_audio"]
            interp.append((label.split(" ·")[0] + " · interpreter", f["p50"] / 1000, f["p95"] / 1000, f["n"]))
    return parts, spread + interp


def _text(x: float, y: float, s: str, fill: str, size: int = 12, anchor: str = "start", weight: str = "400") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" font-family="{FONT}">{s}</text>')


def _rounded_end(x: float, y: float, w: float, h: float, r: float, fill: str) -> str:
    """A bar segment with 4 px rounded corners on its right end only (left end sits on the stack)."""
    r = min(r, w, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{fill}"/>')


def _axis(t: dict[str, str], x0: float, scale: float, top: float, bottom: float, ticks: range) -> list[str]:
    out = []
    for v in ticks:
        x = x0 + v * scale
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="{t["grid"] if v else t["axis"]}" '
                   'stroke-width="1"/>')
        out.append(_text(x, bottom + 16, f"{v} s", t["ink2"], 11, "middle"))
    return out


def _target(t: dict[str, str], x: float, top: float, bottom: float, label: str) -> list[str]:
    return [f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{bottom}" stroke="{t["target"]}" stroke-width="2" '
            'stroke-dasharray="5 4"/>',
            _text(x + 6, top - 8, label, t["ink"], 11)]


def chart_parts(parts: list[tuple[str, list[float]]], t: dict[str, Any]) -> str:
    W, left, right, bar_h, row = 880, 190, 70, 28, 46
    top = 92
    xmax = 8
    scale = (W - left - right) / xmax
    bottom = top + row * len(parts) - (row - bar_h) + 8
    H = bottom + 34
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
           _text(20, 28, "Where the time to first audio goes", t["ink"], 16, weight="600"),
           _text(20, 48, "Median of each part, seconds, assistant questions. Day 9 counts from button release, "
                         "so it has no end-of-speech wait.", t["ink2"], 12)]
    lx = 20
    for i, name in enumerate(PARTS):  # legend, one row above the plot
        out.append(f'<rect x="{lx}" y="62" width="12" height="12" rx="2" fill="{t["series"][i]}"/>')
        out.append(_text(lx + 18, 72, name, t["ink2"], 12))
        lx += 18 + len(name) * 6.6 + 22
    out += _axis(t, left, scale, top - 8, bottom, range(0, xmax + 1))
    out += _target(t, left + TARGET_S * scale, top, bottom, "2.0 s target")
    for j, (label, vals) in enumerate(parts):
        y = top + j * row
        out.append(_text(left - 12, y + bar_h / 2 + 4, label, t["ink"], 12, "end"))
        x = left
        last = max(i for i, v in enumerate(vals) if v > 0)
        for i, v in enumerate(vals):
            if v <= 0:
                continue
            w = v * scale - (0 if i == last else 2)  # 2 px surface gap between segments
            tip = f'<title>{label}: {PARTS[i]} {v:.2f} s</title>'
            if i == last:
                out.append(_rounded_end(x, y, w, bar_h, 4, t["series"][i]).replace("/>", f">{tip}</path>"))
            else:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="{t["series"][i]}">'
                           f'{tip}</rect>')
            if w >= 34:
                out.append(_text(x + w / 2, y + bar_h / 2 + 4, f"{v:.1f}", t["on_series"][i], 11, "middle", "600"))
            x += v * scale
        out.append(_text(x + 8, y + bar_h / 2 + 4, f"{sum(vals):.2f} s", t["ink"], 12, weight="600"))
    out.append("</svg>")
    return "\n".join(out)


def chart_first_audio(spread: list[tuple[str, float, float, int]], t: dict[str, Any]) -> str:
    W, left, right, row = 880, 210, 40, 34
    top = 92
    xmax = 20
    scale = (W - left - right) / xmax
    bottom = top + row * len(spread) - 10
    H = bottom + 34
    c = t["series"][0]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" rx="8" fill="{t["surface"]}"/>',
           _text(20, 28, "Time to first audio: p50 and p95", t["ink"], 16, weight="600"),
           _text(20, 48, "Seconds from the end of speech (hands-free eval) or from button release (live app). "
                         "Target: p95 ≤ 2.0 s.", t["ink2"], 12),
           f'<circle cx="26" cy="68" r="5" fill="{c}"/>', _text(38, 72, "p50 (median)", t["ink2"], 12),
           f'<circle cx="140" cy="68" r="5" fill="{t["surface"]}" stroke="{c}" stroke-width="2"/>',
           _text(152, 72, "p95", t["ink2"], 12)]
    out += _axis(t, left, scale, top - 8, bottom, range(0, xmax + 1, 2))
    out += _target(t, left + TARGET_S * scale, top, bottom, "2.0 s target")
    for j, (label, p50, p95, n) in enumerate(spread):
        y = top + j * row + 8
        x50, x95 = left + p50 * scale, left + p95 * scale
        out.append(_text(left - 12, y + 4, f"{label}", t["ink"], 12, "end"))
        out.append(f'<g><title>{label}: p50 {p50:.2f} s, p95 {p95:.2f} s, {n} runs</title>'
                   f'<line x1="{x50:.1f}" y1="{y}" x2="{x95:.1f}" y2="{y}" stroke="{c}" stroke-width="2"/>'
                   f'<circle cx="{x50:.1f}" cy="{y}" r="5" fill="{c}"/>'
                   f'<circle cx="{x95:.1f}" cy="{y}" r="5" fill="{t["surface"]}" stroke="{c}" stroke-width="2"/></g>')
        out.append(_text(x50 - 10, y + 4, f"{p50:.1f}", t["ink2"], 11, "end"))
        out.append(_text(x95 + 10, y + 4, f"{p95:.1f}", t["ink"], 11, weight="600"))
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    parts, spread = collect()
    for theme, t in THEMES.items():
        suffix = "" if theme == "light" else "_dark"
        (RESULTS / f"chart_parts{suffix}.svg").write_text(chart_parts(parts, t), encoding="utf-8")
        (RESULTS / f"chart_first_audio{suffix}.svg").write_text(chart_first_audio(spread, t), encoding="utf-8")
    print("Median parts (s):")
    for label, vals in parts:
        print(f"  {label:28s} " + " · ".join(f"{v:.2f}" for v in vals) + f"  = {sum(vals):.2f}")
    print("First audio p50 / p95 (s):")
    for label, p50, p95, n in spread:
        print(f"  {label:28s} {p50:.2f} / {p95:.2f}  ({n} runs)")


if __name__ == "__main__":
    main()
