#!/usr/bin/env python3
"""Resumable model inference for the Chinese SimpleQA comparison input."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import model_api

try:
    from utils import secondary
except ImportError:
    secondary = None


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def item_id(row: dict) -> str:
    return hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest()[:20]


def load_done(path: Path, rows: list[dict]) -> dict[int, dict]:
    if not path.exists():
        return {}
    done = {}
    for record in read_jsonl(path):
        idx = record.get("idx")
        if not isinstance(idx, int) or idx >= len(rows):
            continue
        if record.get("id") == item_id(rows[idx]) and str(record.get("generation") or "").strip():
            done[idx] = record
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    rows = read_jsonl(Path(args.input))
    output_path = Path(args.output)
    checkpoint = output_path.parent / "runs" / "generation_checkpoint.jsonl"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(checkpoint, rows)
    todo = [idx for idx in range(len(rows)) if idx not in done]

    use_alt = bool(secondary and args.model in set(getattr(secondary, "ALT_KEY_MODELS", [])))
    disable_params = (
        secondary._build_disable_thinking_params() if use_alt
        else model_api._build_disable_thinking_params()
    )
    if disable_params.get("reasoning_effort") != "none" and not (
        disable_params.get("chat_template_kwargs", {}).get("enable_thinking") is False
    ):
        raise RuntimeError(f"Thinking mode is not disabled for {args.model}: {disable_params}")
    workers = args.workers or (
        secondary.altchat_get_workers() if use_alt else model_api.get_workers("inference")
    )
    print(f"model={args.model} thinking=disabled params={disable_params} total={len(rows)} done={len(done)} todo={len(todo)} workers={workers}", flush=True)

    lock = threading.Lock()
    if todo:
        handle = checkpoint.open("a", encoding="utf-8")

        def work(idx: int) -> dict:
            prompt = rows[idx]["prompt"]
            if use_alt:
                response = secondary.altchat_generate(
                    prompt, model=args.model, temperature=args.temperature, max_tokens=args.max_tokens
                )
            else:
                response = model_api.generate(
                    prompt, model=args.model, temperature=args.temperature, max_tokens=args.max_tokens
                )
            record = {
                "idx": idx,
                "id": item_id(rows[idx]),
                "generation": response or "",
            }
            with lock:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            return record

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(work, idx): idx for idx in todo}
                for count, future in enumerate(as_completed(futures), 1):
                    record = future.result()
                    if str(record["generation"]).strip():
                        done[record["idx"]] = record
                    if count % 250 == 0 or count == len(todo):
                        print(f"model={args.model} successful={len(done)}/{len(rows)}", flush=True)
        finally:
            handle.close()

    if len(done) != len(rows):
        raise RuntimeError(f"Incomplete inference for {args.model}: {len(done)}/{len(rows)}; rerun to retry blanks")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for idx, row in enumerate(rows):
            handle.write(json.dumps({**row, "generation": done[idx]["generation"],
                                     "inference_settings": {"temperature": args.temperature,
                                                            "thinking": "disabled",
                                                            "disable_params": disable_params}},
                                    ensure_ascii=False) + "\n")
    os.replace(temporary, output_path)
    print(json.dumps({"output": str(output_path), "rows": len(rows), "model": args.model}, ensure_ascii=False))


if __name__ == "__main__":
    main()
