#!/usr/bin/env python3
"""Retry only unparsed rows in a single-run HalluReal eval file."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tasks_zh.precise_qa_zh import (
    _IS_HALLUCINATION_PROMPT_EN,
    _IS_HALLUCINATION_PROMPT_ZH,
    _is_anaphora,
    _parse_judge_json,
    _score_one,
)
from utils import model_api as lm


CN_MAP = {
    "correct": "正确",
    "partial": "部分正确",
    "incorrect": "错误",
    "unverifiable": "不可验证",
    "not_attempted": "拒答",
    "unparsed": "未解析",
}


def is_unparsed(row: dict) -> bool:
    reps = row.get("judge_reps") or []
    return not reps or str(reps[0].get("verdict", "")).startswith(("unparsed", "unknown:"))


def score_row(row: dict, language: str, judge_model: str, retries: int) -> dict | None:
    template = _IS_HALLUCINATION_PROMPT_EN if language == "en" else _IS_HALLUCINATION_PROMPT_ZH
    prompt = template.format(
        prompt=row.get("prompt", ""),
        generation=row.get("generation", ""),
        gold_answer=row.get("answer", ""),
    )
    parsed = None
    for _ in range(max(1, retries)):
        raw = lm.generate(prompt, model=judge_model, temperature=0.0, max_tokens=256)
        parsed = _parse_judge_json(raw or "")
        if parsed is not None:
            break
    if parsed is None:
        return None
    return _score_one(parsed, _is_anaphora(row))


def recompute_summary(payload: dict) -> None:
    rows = payload["details"]
    summary = payload["summary"]
    c = sum(row.get("simpleqa_category") == "c" for row in rows)
    i = sum(row.get("simpleqa_category") == "i" for row in rows)
    n = sum(row.get("simpleqa_category") == "n" for row in rows)
    scores = [float(row.get("judge_score", 0)) for row in rows]
    attempted = c + i
    denom = 2 * c + 2 * i + n
    unparsed = sum(is_unparsed(row) for row in rows)
    summary.update({
        "total": len(rows),
        "correct": c,
        "incorrect": i,
        "not_attempted": n,
        "attempted": attempted,
        "overall_correct": c / len(rows) if rows else 0.0,
        "correct_given_attempted": c / attempted if attempted else 0.0,
        "hallucination_rate": i / attempted if attempted else 0.0,
        "not_attempted_rate": n / len(rows) if rows else 0.0,
        "f_score": 2 * c / denom if denom else 0.0,
        "avg_score": statistics.fmean(scores) if scores else 0.0,
        "avg_score_attempted": statistics.fmean(
            float(row.get("judge_score", 0))
            for row in rows
            if row.get("simpleqa_category") != "n"
        ) if attempted else 0.0,
        "score_std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
        "judge_unparsed_count": unparsed,
    })
    summary["reps"] = [{
        "rep": 1,
        "correct": c,
        "incorrect": i,
        "not_attempted": n,
        "partial": sum(row.get("judge_verdict") == "partial" for row in rows),
        "f_score": 2 * c / denom if denom else 0.0,
        "avg_score": statistics.fmean(scores) if scores else 0.0,
        "unparsed": unparsed,
    }]
    summary["stability"] = {
        "judge_repeats": 1,
        "judge_temperature": 0.0,
        "verdict_agree_all3_rate": 1.0,
        "verdict_agree_2of3_rate": 0.0,
        "mean_score_std_across_reps": 0.0,
        "f_score_per_rep": [round(2 * c / denom, 4) if denom else 0.0],
        "f_score_range": 0.0,
        "f_score_std": 0.0,
        "unparsed_any_rep": unparsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--language", choices=("zh", "en"), required=True)
    parser.add_argument("--judge-model", default="GLM-5.2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()

    payload = json.loads(args.eval.read_text(encoding="utf-8"))
    rows = payload.get("details", [])
    pending = [idx for idx, row in enumerate(rows) if is_unparsed(row)]
    print(f"[patch-unparsed] {args.eval}: pending={len(pending)}")
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(score_row, rows[idx], args.language, args.judge_model, args.retries): idx
                for idx in pending
            }
            for future in as_completed(futures):
                idx = futures[future]
                scored = future.result()
                if scored is None:
                    continue
                row = rows[idx]
                row["simpleqa_category"] = scored["cat"]
                row["judge_verdict"] = scored["cat_raw"]
                row["judge_verdict_cn"] = CN_MAP.get(scored["cat_raw"], scored["cat_raw"])
                row["judge_score"] = float(scored["score"])
                row["judge_reps"] = [{
                    "verdict": scored["cat_raw"],
                    "score": scored["score"],
                    "reason": scored.get("reason", ""),
                }]
                row["judge_stability"] = {
                    "agree_all3": True,
                    "agree_2of3": False,
                    "score_std": 0.0,
                    "cats": [scored["cat"]],
                }
    recompute_summary(payload)
    tmp = args.eval.with_suffix(args.eval.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.eval)
    remaining = payload["summary"]["judge_unparsed_count"]
    print(f"[patch-unparsed] remaining={remaining}")
    raise SystemExit(0 if remaining == 0 else 1)


if __name__ == "__main__":
    main()
