#!/usr/bin/env python3
"""Resumable HalluLens or Chinese SimpleQA grading over existing generations."""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import os
import re
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tasks_zh.precise_qa_zh import (  # noqa: E402
    _IS_HALLUCINATION_PROMPT_EN,
    _IS_HALLUCINATION_PROMPT_ZH,
    _is_anaphora,
    _parse_judge_json,
    _score_one,
)
from utils import model_api as lm  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def repair_partial_line(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(size - 1)
        if handle.read(1) == b"\n":
            return
        position = size - 1
        while position >= 0:
            handle.seek(position)
            if handle.read(1) == b"\n":
                handle.truncate(position + 1)
                return
            position -= 1
        handle.truncate(0)


def load_done(path: Path) -> dict[int, dict]:
    repair_partial_line(path)
    done = {}
    if not path.exists():
        return done
    for row in read_jsonl(path):
        # An empty raw response means the API retries were exhausted.  It must
        # not be treated as a legitimate "not attempted" verdict on resume;
        # rerun that item and let the later successful record replace it.
        if (
            isinstance(row.get("idx"), int)
            and str(row.get("raw") or "").strip()
            and row.get("scored", {}).get("cat_raw") != "unparsed"
            and not str(row.get("scored", {}).get("cat_raw", "")).startswith("unknown:")
        ):
            done[row["idx"]] = row
    return done


def logical_id(row: dict) -> str:
    text = "\n".join([row.get("prompt", ""), row.get("answer", ""), row.get("generation", "")])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def extract_simpleqa_template(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "GRADER_TEMPLATE":
                    value = node.value
                    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
                        value = value.func.value
                    return ast.literal_eval(value).strip()
    raise RuntimeError(f"GRADER_TEMPLATE not found in {path}")


def make_prompt(row: dict, protocol: str, language: str, simpleqa_template: str) -> str:
    if protocol == "simpleqa":
        return simpleqa_template.format(
            question=row.get("prompt", ""),
            target=row.get("answer", ""),
            predicted_answer=row.get("generation", ""),
        )
    template = _IS_HALLUCINATION_PROMPT_EN if language == "en" else _IS_HALLUCINATION_PROMPT_ZH
    return template.format(
        prompt=row.get("prompt", ""),
        generation=row.get("generation", ""),
        gold_answer=row.get("answer", ""),
    )


def run_rep(
    rows: list[dict], protocol: str, language: str, simpleqa_template: str,
    judge_model: str, temperature: float, workers: int, parse_retries: int,
    rep_path: Path, rep_no: int,
) -> list[dict]:
    done = load_done(rep_path)
    for idx, record in list(done.items()):
        if idx >= len(rows) or record.get("id") != logical_id(rows[idx]):
            # The answer may have been repaired after an earlier empty model
            # response.  Invalidate only that item's old judge record and
            # append a fresh verdict; preserve every unaffected checkpoint.
            done.pop(idx, None)
    todo = [idx for idx in range(len(rows)) if idx not in done]
    print(
        f"[{protocol}] rep={rep_no} temp={temperature} total={len(rows)} "
        f"done={len(done)} todo={len(todo)} workers={workers}", flush=True,
    )
    if todo:
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        lock = threading.Lock()
        output = rep_path.open("a", encoding="utf-8")

        def work(idx: int) -> dict:
            prompt = make_prompt(rows[idx], protocol, language, simpleqa_template)
            raw = ""
            parsed = None
            attempts = 0
            for attempts in range(1, max(1, parse_retries) + 1):
                raw = lm.generate(
                    prompt, model=judge_model, temperature=temperature,
                    max_tokens=16 if protocol == "simpleqa" else 256,
                ) or ""
                if protocol == "simpleqa":
                    match = re.search(r"(A|B|C)", raw)
                    parsed = match.group(0) if match else "C"
                    break
                parsed = _parse_judge_json(raw)
                if parsed is not None:
                    break
            if protocol == "simpleqa":
                scored = {
                    "letter": parsed,
                    "category": {"A": "correct", "B": "incorrect", "C": "not_attempted"}[parsed],
                }
            else:
                scored = _score_one(parsed, _is_anaphora(rows[idx]))
            record = {
                "idx": idx,
                "id": logical_id(rows[idx]),
                "rep": rep_no,
                "temperature": temperature,
                "raw": raw,
                "parsed": parsed,
                "scored": scored,
                "attempts": attempts,
            }
            with lock:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
            return record

        completed = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(work, idx): idx for idx in todo}
                for future in as_completed(futures):
                    record = future.result()
                    # Empty API responses are transport failures, not genuine
                    # abstentions.  Keep them in the append-only audit log but
                    # do not mark the item complete; the recursive resume below
                    # will retry only those failed items.
                    if str(record.get("raw") or "").strip():
                        done[record["idx"]] = record
                    completed += 1
                    if completed % 250 == 0 or completed == len(todo):
                        print(f"[{protocol}] rep={rep_no} {len(done)}/{len(rows)}", flush=True)
        finally:
            output.close()
    if len(done) != len(rows):
        print(f"[{protocol}] rep={rep_no} retrying transport failures: {len(rows) - len(done)}", flush=True)
        return run_rep(
            rows, protocol, language, simpleqa_template, judge_model, temperature,
            workers, parse_retries, rep_path, rep_no,
        )
    return [done[idx] for idx in range(len(rows))]


def aggregate_simpleqa(
    rows: list[dict], reps: list[list[dict]], temperatures: list[float], judge_model: str, template: str,
) -> dict:
    """Aggregate repeated SimpleQA grading by per-item majority vote.

    The upstream evaluator supports ``n_repeats`` by duplicating the full
    dataset.  For cross-protocol analysis we additionally retain the three
    verdicts for each original item so judge stability is measurable.
    """
    rep_categories = [[item["scored"]["category"] for item in rep] for rep in reps]
    categories = []
    for idx in range(len(rows)):
        votes = collections.Counter(values[idx] for values in rep_categories)
        categories.append(votes.most_common(1)[0][0])
    counts = collections.Counter(categories)
    total = len(rows)
    correct = counts["correct"]
    incorrect = counts["incorrect"]
    not_attempted = counts["not_attempted"]
    attempted = correct + incorrect
    accuracy_given_attempted = correct / attempted if attempted else 0.0
    overall_correct = correct / total if total else 0.0
    f1 = (
        2 * accuracy_given_attempted * overall_correct
        / (accuracy_given_attempted + overall_correct)
        if accuracy_given_attempted + overall_correct > 0 else 0.0
    )
    details = []
    for idx, row in enumerate(rows):
        items = [rep[idx] for rep in reps]
        verdicts = [item["scored"]["category"] for item in items]
        votes = collections.Counter(verdicts)
        out = dict(row)
        out.update(
            {
                "simpleqa_grade_letter": {"correct": "A", "incorrect": "B", "not_attempted": "C"}[categories[idx]],
                "simpleqa_grade": categories[idx],
                "simpleqa_grader_raw": items[0]["raw"],
                "judge_reps": [
                    {"letter": item["scored"]["letter"], "category": item["scored"]["category"],
                     "raw": item["raw"], "temperature": temperature}
                    for item, temperature in zip(items, temperatures)
                ],
                "judge_stability": {
                    "category_agree_all": len(set(verdicts)) == 1,
                    "category_agree_majority": votes.most_common(1)[0][1] >= 2,
                },
            }
        )
        details.append(out)
    return {
        "summary": {
            "protocol": "ChineseSimpleQA_GRADER_TEMPLATE",
            "judge_model": judge_model,
            "judge_repeats": len(reps),
            "judge_temperatures": temperatures,
            "judge_aggregate": "majority" if len(reps) > 1 else "single_run",
            "grader_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
            "total": total,
            "correct": correct,
            "incorrect": incorrect,
            "not_attempted": not_attempted,
            "attempted": attempted,
            "overall_correct": overall_correct,
            "accuracy_given_attempted": accuracy_given_attempted,
            "not_attempted_rate": not_attempted / total if total else 0.0,
            "f1": f1,
            "reps": [
                {
                    "rep": index + 1,
                    "temperature": temperatures[index],
                    "correct": values.count("correct"),
                    "incorrect": values.count("incorrect"),
                    "not_attempted": values.count("not_attempted"),
                }
                for index, values in enumerate(rep_categories)
            ],
            "stability": {
                "category_agree_all_rate": sum(
                    row["judge_stability"]["category_agree_all"] for row in details
                ) / len(details) if details else 0.0,
                "category_agree_majority_rate": sum(
                    row["judge_stability"]["category_agree_majority"] for row in details
                ) / len(details) if details else 0.0,
            },
        },
        "details": details,
    }


def hallulens_rep_metric(scored: list[dict], rep_no: int, temperature: float) -> dict:
    counts = collections.Counter(item["cat"] for item in scored)
    c, i, n = counts["c"], counts["i"], counts["n"]
    denominator = 2 * c + 2 * i + n
    scores = [float(item["score"]) for item in scored]
    return {
        "rep": rep_no,
        "temperature": temperature,
        "correct": c,
        "incorrect": i,
        "not_attempted": n,
        "f_score": 2 * c / denominator if denominator else 0.0,
        "avg_score": sum(scores) / len(scores) if scores else 0.0,
        "unparsed": sum(item.get("cat_raw") == "unparsed" for item in scored),
    }


def aggregate_hallulens(
    rows: list[dict], reps: list[list[dict]], temperatures: list[float], judge_model: str,
) -> dict:
    rep_scored = [[record["scored"] for record in rep] for rep in reps]
    details = []
    for idx, row in enumerate(rows):
        scored = [rep[idx] for rep in rep_scored]
        cats = [item["cat"] for item in scored]
        scores = [float(item["score"]) for item in scored]
        vote = collections.Counter(cats).most_common()
        if vote[0][1] >= 2 or len(reps) == 1:
            category = vote[0][0]
        else:
            mean_score = sum(scores) / len(scores)
            category = "c" if mean_score >= 3.5 else ("i" if mean_score <= 1.5 else "n")
        verdicts = [item.get("cat_raw", "unknown") for item in scored]
        out = dict(row)
        out["simpleqa_category"] = category
        out["judge_verdict"] = collections.Counter(verdicts).most_common(1)[0][0]
        out["judge_score"] = round(sum(scores) / len(scores), 3)
        out["judge_reps"] = [
            {
                "verdict": item.get("cat_raw", "unknown"),
                "score": item["score"],
                "reason": item.get("reason", ""),
                "category": item["cat"],
                "temperature": temperature,
            }
            for item, temperature in zip(scored, temperatures)
        ]
        out["judge_stability"] = {
            "category_agree_all": len(set(cats)) == 1,
            "category_agree_majority": vote[0][1] >= 2,
            "score_std": round(statistics.pstdev(scores), 4) if len(scores) > 1 else 0.0,
        }
        details.append(out)

    counts = collections.Counter(row["simpleqa_category"] for row in details)
    c, i, n = counts["c"], counts["i"], counts["n"]
    attempted = c + i
    denominator = 2 * c + 2 * i + n
    scores = [float(row["judge_score"]) for row in details]
    rep_metrics = [
        hallulens_rep_metric(scored, idx + 1, temperatures[idx])
        for idx, scored in enumerate(rep_scored)
    ]
    return {
        "summary": {
            "protocol": "hallulens_v2_1to5",
            "judge_model": judge_model,
            "judge_repeats": len(reps),
            "judge_temperatures": temperatures,
            "judge_aggregate": "majority",
            "total": len(details),
            "correct": c,
            "incorrect": i,
            "not_attempted": n,
            "attempted": attempted,
            "overall_correct": c / len(details) if details else 0.0,
            "correct_given_attempted": c / attempted if attempted else 0.0,
            "hallucination_rate": i / attempted if attempted else 0.0,
            "not_attempted_rate": n / len(details) if details else 0.0,
            "f_score": 2 * c / denominator if denominator else 0.0,
            "avg_score": sum(scores) / len(scores) if scores else 0.0,
            "reps": rep_metrics,
            "stability": {
                "category_agree_all_rate": sum(
                    row["judge_stability"]["category_agree_all"] for row in details
                ) / len(details) if details else 0.0,
                "category_agree_majority_rate": sum(
                    row["judge_stability"]["category_agree_majority"] for row in details
                ) / len(details) if details else 0.0,
                "mean_score_std": sum(
                    row["judge_stability"]["score_std"] for row in details
                ) / len(details) if details else 0.0,
            },
        },
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["hallulens", "simpleqa"], required=True)
    parser.add_argument("--generation", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--language", choices=["zh", "en"], default="zh")
    parser.add_argument("--judge-model", default="GLM-5.2")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--parse-retries", type=int, default=2)
    parser.add_argument(
        "--simpleqa-repeats", type=int, default=1,
        help="Number of independent SimpleQA grading passes (default: 1).",
    )
    parser.add_argument(
        "--simpleqa-temperature", type=float, default=0.0,
        help="Temperature used for every SimpleQA grading pass (default: 0).",
    )
    parser.add_argument(
        "--judge-repeats", type=int, default=None,
        help=(
            "Override the number of HalluLens judging passes. Use together with "
            "--judge-temperature for a matched repeat design; the historical "
            "default remains three passes at [0, 1, 1]."
        ),
    )
    parser.add_argument(
        "--judge-temperature", type=float, default=None,
        help="Use one fixed temperature for every HalluLens judging pass.",
    )
    args = parser.parse_args()

    rows = read_jsonl(Path(args.generation))
    if not rows:
        raise RuntimeError("Generation file is empty")
    if any(not row.get("generation", "").strip() for row in rows):
        raise RuntimeError("Generation file contains empty responses")

    simpleqa_code = ROOT / "simpleAQ/code/ChineseSimpleQA/chinese_simpleqa_eval.py"
    simpleqa_template = extract_simpleqa_template(simpleqa_code)
    output_dir = Path(args.output_dir)
    workers = args.workers or lm.get_workers("judge")
    if args.protocol == "simpleqa":
        if args.simpleqa_repeats < 1:
            raise ValueError("--simpleqa-repeats must be at least 1")
        temperatures = [args.simpleqa_temperature] * args.simpleqa_repeats
    else:
        if args.judge_repeats is not None and args.judge_repeats < 1:
            raise ValueError("--judge-repeats must be at least 1")
        if args.judge_temperature is not None:
            temperatures = [args.judge_temperature] * (args.judge_repeats or 3)
        elif args.judge_repeats is None:
            # Preserve the historical official HalluLens protocol unless the
            # caller explicitly asks for a matched experimental configuration.
            temperatures = [0.0, 1.0, 1.0]
        else:
            temperatures = [0.0] * args.judge_repeats
    reps = []
    for rep_no, temperature in enumerate(temperatures, 1):
        reps.append(
            run_rep(
                rows, args.protocol, args.language, simpleqa_template,
                args.judge_model, temperature, workers, args.parse_retries,
                output_dir / f"runs/rep{rep_no}_temp{temperature:g}.jsonl", rep_no,
            )
        )

    if args.protocol == "simpleqa":
        payload = aggregate_simpleqa(rows, reps, temperatures, args.judge_model, simpleqa_template)
    else:
        payload = aggregate_hallulens(rows, reps, temperatures, args.judge_model)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / ("eval_results.json" if args.protocol == "simpleqa" else "eval_results_3runs.json")
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output_path)
    print(json.dumps({"output": str(output_path), "summary": payload["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
