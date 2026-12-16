#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build three-run judge stability results from one existing run plus two new runs.

The existing eval_results.json is treated as run 1 (temperature 0.0). Two new
GLM-5.2 judge runs are executed at temperature 1.0 and persisted incrementally.
The original eval_results.json is never overwritten.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tasks_zh.precise_qa_zh import (  # noqa: E402
    _IS_HALLUCINATION_PROMPT_EN,
    _IS_HALLUCINATION_PROMPT_ZH,
    _is_anaphora,
    _parse_judge_json,
    _score_one,
)
from utils import model_api as lm  # noqa: E402


MODEL_ORDER = [
    "Kimi-K3",
    "Kimi-K2.6",
    "Kimi-K2.5",
    "DeepSeek-V4-Flash-0731",
    "GLM-5.2",
    "Hy3",
    "Qwen3.5-397B-A17B",
    "Qwen3.5-122B-A10B",
    "Ling-3.0-Flash",
]


def _repair_trailing_partial_line(path: str) -> None:
    """Drop only an incomplete trailing JSONL fragment left by an interrupted run."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return
        pos = size - 1
        while pos >= 0:
            f.seek(pos)
            if f.read(1) == b"\n":
                f.truncate(pos + 1)
                return
            pos -= 1
        f.truncate(0)


def _load_done(path: str) -> dict[int, dict]:
    _repair_trailing_partial_line(path)
    done = {}
    if not os.path.isfile(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row.get("idx"), int):
                done[row["idx"]] = row
    return done


def _logical_id(row: dict) -> str:
    payload = "\n".join([
        row.get("prompt", ""), row.get("answer", ""), row.get("generation", "")
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _judge_prompt(row: dict, language: str) -> str:
    template = _IS_HALLUCINATION_PROMPT_EN if language == "en" else _IS_HALLUCINATION_PROMPT_ZH
    return template.format(
        prompt=row.get("prompt", ""),
        generation=row.get("generation", ""),
        gold_answer=row.get("answer", ""),
    )


def _run_one_rep(
    details: list[dict], language: str, model: str, judge_model: str,
    temperature: float, workers: int, parse_retries: int, path: str, rep_no: int,
) -> list[dict]:
    done = _load_done(path)
    todo = [idx for idx in range(len(details)) if idx not in done]
    print(
        f"[{language}/{model}] judge run {rep_no}: total={len(details)} "
        f"done={len(done)} todo={len(todo)} temp={temperature} workers={workers}",
        flush=True,
    )
    if todo:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        lock = threading.Lock()
        out = open(path, "a", encoding="utf-8")

        def work(idx: int) -> dict:
            prompt = _judge_prompt(details[idx], language)
            raw = ""
            parsed = None
            attempts = 0
            for attempts in range(1, max(1, parse_retries) + 1):
                raw = lm.generate(
                    prompt, model=judge_model, temperature=temperature, max_tokens=256
                )
                parsed = _parse_judge_json(raw or "")
                if parsed is not None:
                    break
            scored = _score_one(parsed, _is_anaphora(details[idx]))
            record = {
                "idx": idx,
                "id": _logical_id(details[idx]),
                "rep": rep_no,
                "temperature": temperature,
                "raw": raw,
                "parsed": parsed,
                "scored": scored,
                "attempts": attempts,
            }
            with lock:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
            return record

        completed = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(work, idx): idx for idx in todo}
                for fut in as_completed(futures):
                    record = fut.result()
                    done[record["idx"]] = record
                    completed += 1
                    if completed % 250 == 0 or completed == len(todo):
                        print(
                            f"[{language}/{model}] run {rep_no}: "
                            f"{len(done)}/{len(details)} complete",
                            flush=True,
                        )
        finally:
            out.close()

    missing = [idx for idx in range(len(details)) if idx not in done]
    if missing:
        raise RuntimeError(f"{language}/{model} run {rep_no} missing {len(missing)} rows")
    mismatched = [
        idx for idx, row in enumerate(details) if done[idx].get("id") != _logical_id(row)
    ]
    if mismatched:
        raise RuntimeError(
            f"{language}/{model} run {rep_no} input changed at {len(mismatched)} rows; "
            "remove the run JSONL before retrying"
        )
    return [done[idx] for idx in range(len(details))]


def _metric(scored: list[dict], rep: int, temperature: float) -> dict:
    cats = collections.Counter(item["cat"] for item in scored)
    c, i, n = cats.get("c", 0), cats.get("i", 0), cats.get("n", 0)
    denom = 2 * c + 2 * i + n
    scores = [float(item["score"]) for item in scored]
    return {
        "rep": rep,
        "temperature": temperature,
        "correct": c,
        "incorrect": i,
        "not_attempted": n,
        "f_score": 2 * c / denom if denom else 0.0,
        "avg_score": sum(scores) / len(scores) if scores else 0.0,
        "unparsed": sum(item.get("cat_raw") == "unparsed" for item in scored),
    }


def _cohen_kappa(left: list[str], right: list[str]) -> float:
    labels = sorted(set(left) | set(right))
    n = len(left)
    if not n:
        return 0.0
    observed = sum(a == b for a, b in zip(left, right)) / n
    lc = collections.Counter(left)
    rc = collections.Counter(right)
    expected = sum((lc[label] / n) * (rc[label] / n) for label in labels)
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def _aggregate(
    details: list[dict], run2: list[dict], run3: list[dict], language: str,
    model: str, judge_model: str, original_summary: dict,
) -> dict:
    rep_scored = [[], [], []]
    output_details = []
    for idx, source in enumerate(details):
        old_rep = (source.get("judge_reps") or [{}])[0]
        old_scored = _score_one(old_rep, _is_anaphora(source))
        new2 = run2[idx]["scored"]
        new3 = run3[idx]["scored"]
        scored = [old_scored, new2, new3]
        for rep_idx in range(3):
            rep_scored[rep_idx].append(scored[rep_idx])

        cats = [item["cat"] for item in scored]
        scores = [float(item["score"]) for item in scored]
        vote = collections.Counter(cats).most_common()
        if vote[0][1] >= 2:
            aggregate_cat = vote[0][0]
        else:
            mean_score = sum(scores) / 3
            aggregate_cat = "c" if mean_score >= 3.5 else ("i" if mean_score <= 1.5 else "n")
        verdicts = [item.get("cat_raw", "unknown") for item in scored]
        aggregate_verdict = collections.Counter(verdicts).most_common(1)[0][0]
        out = dict(source)
        out["simpleqa_category"] = aggregate_cat
        out["judge_verdict"] = aggregate_verdict
        out["judge_score"] = round(sum(scores) / 3, 3)
        out["judge_reps"] = [
            {
                "verdict": item.get("cat_raw", "unknown"),
                "score": item["score"],
                "reason": item.get("reason", ""),
                "category": item["cat"],
                "temperature": temp,
            }
            for item, temp in zip(scored, [0.0, 1.0, 1.0])
        ]
        out["judge_stability"] = {
            "category_agree_all3": len(set(cats)) == 1,
            "category_agree_2of3": vote[0][1] >= 2,
            "verdict_agree_all3": len(set(verdicts)) == 1,
            "score_agree_all3": len(set(scores)) == 1,
            "score_std": round(statistics.pstdev(scores), 4),
            "categories": cats,
            "scores": scores,
        }
        output_details.append(out)

    rep_metrics = [
        _metric(rep_scored[0], 1, 0.0),
        _metric(rep_scored[1], 2, 1.0),
        _metric(rep_scored[2], 3, 1.0),
    ]
    n_rows = len(details)
    aggregate_cats = collections.Counter(r["simpleqa_category"] for r in output_details)
    c = aggregate_cats.get("c", 0)
    i = aggregate_cats.get("i", 0)
    n = aggregate_cats.get("n", 0)
    denom = 2 * c + 2 * i + n
    aggregate_scores = [r["judge_score"] for r in output_details]
    pairwise_kappas = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        pairwise_kappas.append(
            _cohen_kappa(
                [x["cat"] for x in rep_scored[a]],
                [x["cat"] for x in rep_scored[b]],
            )
        )
    f_values = [m["f_score"] for m in rep_metrics]
    avg_values = [m["avg_score"] for m in rep_metrics]
    stability = {
        "judge_repeats": 3,
        "judge_temperatures": [0.0, 1.0, 1.0],
        "category_agree_all3_rate": sum(
            r["judge_stability"]["category_agree_all3"] for r in output_details
        ) / n_rows,
        "category_agree_2of3_rate": sum(
            r["judge_stability"]["category_agree_2of3"] for r in output_details
        ) / n_rows,
        "verdict_agree_all3_rate": sum(
            r["judge_stability"]["verdict_agree_all3"] for r in output_details
        ) / n_rows,
        "score_agree_all3_rate": sum(
            r["judge_stability"]["score_agree_all3"] for r in output_details
        ) / n_rows,
        "mean_score_std_across_reps": sum(
            r["judge_stability"]["score_std"] for r in output_details
        ) / n_rows,
        "pairwise_category_kappa": [round(v, 4) for v in pairwise_kappas],
        "mean_pairwise_category_kappa": round(sum(pairwise_kappas) / 3, 4),
        "f_score_per_rep": [round(v, 6) for v in f_values],
        "f_score_range": round(max(f_values) - min(f_values), 6),
        "f_score_std": round(statistics.pstdev(f_values), 6),
        "avg_score_per_rep": [round(v, 6) for v in avg_values],
        "avg_score_range": round(max(avg_values) - min(avg_values), 6),
        "avg_score_std": round(statistics.pstdev(avg_values), 6),
        "unparsed_per_rep": [m["unparsed"] for m in rep_metrics],
    }
    summary = {
        "benchmark": "precise_qa_en" if language == "en" else "precise_qa_zh",
        "language": language,
        "model": model,
        "judge_model": judge_model,
        "judge_repeats": 3,
        "judge_temperatures": [0.0, 1.0, 1.0],
        "judge_aggregate": "majority",
        "baseline_eval_file": "eval_results.json",
        "total": n_rows,
        "correct": c,
        "incorrect": i,
        "not_attempted": n,
        "attempted": c + i,
        "overall_correct": c / n_rows if n_rows else 0.0,
        "hallucination_rate": i / (c + i) if c + i else 0.0,
        "not_attempted_rate": n / n_rows if n_rows else 0.0,
        "f_score": 2 * c / denom if denom else 0.0,
        "avg_score": sum(aggregate_scores) / n_rows if n_rows else 0.0,
        "reps": rep_metrics,
        "stability": stability,
        "original_single_run_summary": {
            key: original_summary.get(key)
            for key in ["f_score", "avg_score", "hallucination_rate", "not_attempted_rate"]
        },
    }
    return {"summary": summary, "details": output_details}


def run_model(
    base_dir: str, language: str, model: str, judge_model: str,
    temperature: float, workers: int, parse_retries: int,
) -> str:
    model_dir = os.path.join(base_dir, model)
    eval_path = os.path.join(model_dir, "eval_results.json")
    with open(eval_path, encoding="utf-8") as f:
        original = json.load(f)
    details = original.get("details", [])
    if not details:
        raise RuntimeError(f"empty details: {eval_path}")
    run_dir = os.path.join(model_dir, "judge_stability_runs")
    run2 = _run_one_rep(
        details, language, model, judge_model, temperature, workers, parse_retries,
        os.path.join(run_dir, "rep2_temp1.jsonl"), 2,
    )
    run3 = _run_one_rep(
        details, language, model, judge_model, temperature, workers, parse_retries,
        os.path.join(run_dir, "rep3_temp1.jsonl"), 3,
    )
    payload = _aggregate(
        details, run2, run3, language, model, judge_model, original.get("summary", {})
    )
    out_path = os.path.join(model_dir, "eval_results_3runs.json")
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, out_path)
    s = payload["summary"]
    st = s["stability"]
    print(
        f"[{language}/{model}] COMPLETE F={s['f_score']:.4f} "
        f"all3={st['category_agree_all3_rate']:.2%} "
        f"kappa={st['mean_pairwise_category_kappa']:.4f} "
        f"Fstd={st['f_score_std']:.4f} -> {out_path}",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", choices=["zh", "en"], required=True)
    parser.add_argument("--base_dir", required=True)
    parser.add_argument("--models", default=",".join(MODEL_ORDER))
    parser.add_argument("--judge_model", default="GLM-5.2")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--parse_retries", type=int, default=2)
    args = parser.parse_args()
    workers = args.workers or lm.get_workers("judge")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for model in models:
        run_model(
            args.base_dir, args.language, model, args.judge_model,
            args.temperature, workers, args.parse_retries,
        )


if __name__ == "__main__":
    main()
