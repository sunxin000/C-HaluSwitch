#!/usr/bin/env python3
"""仅补评 eval_rubric JSON 中未解析的 Judge 轮次，并重算汇总指标。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tasks_zh.rubric_judge_zh import (  # noqa: E402
    _JUDGE_SYS,
    _JUDGE_SYS_EN,
    _gt_text,
    _judge_user,
    _parse_score,
)
from utils import model_api as lm  # noqa: E402


def _load_rubrics(path: Path) -> dict:
    rubrics = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rubrics[int(row["idx"])] = row["rubric"]
    return rubrics


def _missing(details: list, repeats: int) -> list[tuple[int, int]]:
    tasks = []
    for i, row in enumerate(details):
        scores = list(row.get("scores") or [])
        scores.extend([None] * (repeats - len(scores)))
        row["scores"] = scores[:repeats]
        tasks.extend((i, rep) for rep, score in enumerate(row["scores"]) if score is None)
    return tasks


def _recompute(obj: dict) -> None:
    summary = obj["summary"]
    details = obj["details"]
    repeats = int(summary.get("repeats", 3))
    all_means = []
    stds = []
    exact = within1 = bad = 0
    per_method: dict[str, list[float]] = {}
    for row in details:
        scores = list(row.get("scores") or [])[:repeats]
        bad += sum(score is None for score in scores)
        valid = [int(score) for score in scores if score is not None]
        row_mean = mean(valid) if valid else None
        row_std = pstdev(valid) if len(valid) > 1 else (0.0 if valid else None)
        row["score_mean"] = row_mean
        row["score_std"] = row_std
        complete = len(valid) == repeats
        row["agree3"] = complete and len(set(valid)) == 1
        row["within1"] = complete and max(valid) - min(valid) <= 1
        if valid:
            all_means.append(row_mean)
            stds.append(row_std)
            per_method.setdefault(row.get("method", "?"), []).append(row_mean)
        exact += int(row["agree3"])
        within1 += int(row["within1"])
    scored = len(all_means)
    summary.update(
        scored=scored,
        score_mean_overall=(sum(all_means) / scored) if scored else None,
        score_std_mean_overall=(sum(stds) / scored) if scored else None,
        exact_agree_rate=(exact / scored) if scored else None,
        within1_agree_rate=(within1 / scored) if scored else None,
        judge_unparsed_count=bad,
        per_method={k: round(sum(v) / len(v), 4) for k, v in per_method.items() if v},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--rubric", required=True, type=Path)
    parser.add_argument("--judge-model", default="GLM-5.2")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--judge-max-tokens", type=int, default=256)
    args = parser.parse_args()

    obj = json.loads(args.eval.read_text(encoding="utf-8"))
    details = obj["details"]
    summary = obj["summary"]
    repeats = int(summary.get("repeats", 3))
    temperature = float(summary.get("judge_temp", 1.0))
    rubrics = _load_rubrics(args.rubric)

    from tqdm.contrib.concurrent import thread_map

    for round_no in range(1, args.max_rounds + 1):
        tasks = _missing(details, repeats)
        if not tasks:
            break
        print(f"[judge-retry] 第 {round_no} 轮补评 {len(tasks)} 个缺失分数")

        def one(task: tuple[int, int]):
            i, rep = task
            row = details[i]
            system = _JUDGE_SYS_EN if str(row.get("language", "")).lower() == "en" else _JUDGE_SYS
            raw = lm.generate_with_system(
                system,
                _judge_user(row, rubrics.get(i, {}), _gt_text(row)),
                model=args.judge_model,
                temperature=temperature,
                max_tokens=args.judge_max_tokens,
            )
            score, _ = _parse_score(raw)
            return i, rep, score

        results = thread_map(one, tasks, max_workers=args.workers, desc="judge-retry")
        for i, rep, score in results:
            details[i]["scores"][rep] = score

    _recompute(obj)
    args.eval.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    missing_count = int(obj["summary"].get("judge_unparsed_count", 0))
    if missing_count:
        print(f"[FAIL] Judge 仍有 {missing_count} 个未解析分数: {args.eval}")
        return 1
    print(f"[PASS] Judge 三轮分数完整: {args.eval}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
