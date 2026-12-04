"""Where does the LLM's time to first token go? Ollama's own timings per request.

Runs every tool question's reference text (correct language, no STT) through the
Ollama assistant and records, per HTTP request: tokens read (prompt eval) and their
time, tokens generated and their time, model load time, and the wall-clock time
to the first answer token. Read-only on the pipeline: the client is wrapped.

Usage:
    python -m eval.llm_profile
    python -m eval.llm_profile --model qwen2.5:1.5b --num-ctx 2048
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from eval.wer import load


class RecordingClient:
    """Wraps ollama.Client.chat and keeps the final chunk's metrics of each request."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.requests: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any):
        t0 = time.perf_counter()
        first = None
        for chunk in self.client.chat(**kwargs):
            if first is None and (chunk.message.content or chunk.message.tool_calls):
                first = (time.perf_counter() - t0) * 1000
            if chunk.done:
                ns = 1e-6
                self.requests.append({
                    "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "first_output_ms": round(first, 1) if first else None,
                    "load_ms": round((chunk.load_duration or 0) * ns, 1),
                    "prompt_tokens": chunk.prompt_eval_count or 0,
                    "prompt_ms": round((chunk.prompt_eval_duration or 0) * ns, 1),
                    "gen_tokens": chunk.eval_count or 0,
                    "gen_ms": round((chunk.eval_duration or 0) * ns, 1),
                })
            yield chunk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--model", default=None)
    ap.add_argument("--num-ctx", type=int, default=None)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", default="results/llm_profile_raw.jsonl")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import ollama

    from functions.tools import ShopFloor
    from pipeline.llm import make_assistant

    kw = {"num_ctx": args.num_ctx} if args.num_ctx else {}
    rec = RecordingClient(ollama.Client(timeout=120))
    assistant = make_assistant("ollama", args.model, client=rec, **kw)
    assistant.warmup()
    items = [i for i in load(args.dataset) if i["route"] == "tool"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w", encoding="utf-8") as f:
        for rep in range(args.reps):
            for item in items:
                assistant.shop, rec.requests = ShopFloor(), []
                assistant.reset()
                result = assistant.respond(item["text"], item["lang"])
                row = {"id": item["id"], "rep": rep, "model": assistant.model, "first_token_ms": result.first_token_ms,
                       "prefetched": result.prefetched, "tools": [c.name for c in result.tool_calls],
                       "answer": result.text.strip(),
                       "requests": rec.requests}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                parts = " | ".join(f"read {r['prompt_tokens']} tok {r['prompt_ms']:.0f} ms, gen {r['gen_tokens']} tok "
                                   f"{r['gen_ms']:.0f} ms" for r in rec.requests)
                print(f"{item['id']} first token {result.first_token_ms:6.0f} ms | {parts}\n    {result.text.strip()[:110]}",
                      flush=True)

    def med(xs: list[float]) -> str:
        return f"{statistics.median(xs):.0f}" if xs else "-"

    tool_rounds = [r for r in rows if len(r["requests"]) >= 2]
    print(f"\n{assistant.model}: first token median {med([r['first_token_ms'] for r in rows])} ms over {len(rows)} turns")
    for k, name in ((0, "request 1 (tool call)"), (1, "request 2 (answer)")):
        reqs = [r["requests"][k] for r in tool_rounds]
        print(f"  {name}: read {med([q['prompt_tokens'] for q in reqs])} tok in {med([q['prompt_ms'] for q in reqs])} ms, "
              f"generate {med([q['gen_tokens'] for q in reqs])} tok in {med([q['gen_ms'] for q in reqs])} ms, "
              f"wall {med([q['wall_ms'] for q in reqs])} ms, first output {med([q['first_output_ms'] or 0 for q in reqs])} ms")


if __name__ == "__main__":
    main()
