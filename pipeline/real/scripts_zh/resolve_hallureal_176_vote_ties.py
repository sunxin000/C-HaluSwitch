#!/usr/bin/env python3
"""对五模型首轮分类中最高票并列的题目执行限制候选复投。"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("enable_thinking", "false")
os.environ.setdefault("disable_thinking_mode", "none")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts_zh.reclassify_hallureal_176_vote import (  # noqa: E402
    MODELS, OUTPUT_DIR, SUMMARY, parse_json,
)
from utils import model_api  # noqa: E402

LOCK = threading.Lock()


def paths(round_no: int):
    return (
        OUTPUT_DIR / f"runoff_round{round_no}_votes.jsonl",
        OUTPUT_DIR / f"runoff_round{round_no}_summary.json",
    )


def input_details(round_no: int):
    source = SUMMARY if round_no == 1 else paths(round_no - 1)[1]
    payload = json.loads(source.read_text(encoding="utf-8"))
    return [row for row in payload["details"] if row["is_tie"]]


def candidates_for(row: dict):
    return [(x["L1"], x["L2"]) for x in row["winners"]]


def classify(row: dict, model: str, round_no: int, attempts: int = 4):
    candidates = candidates_for(row)
    allowed = "\n".join(f'{i + 1}. {l1}/{l2}' for i, (l1, l2) in enumerate(candidates))
    prompt = f"""五模型学科分类首轮出现最高票并列。请作为独立分类员，只根据问题和金标答案，从并列候选中选择唯一最合适的一项。

【并列候选；只能选择其中之一】
{allowed}

【规则】
1. 分类问题实际考查的知识点，不按题中实体通常所属领域分类。
2. 询问毕业学校、学位、专业或教育经历通常考查教育学；作品、赛事、地理、历史等按问题所问事实归类。
3. 必须原样返回一个候选的 L1/L2，不得创造新类别或输出多个候选。

问题：{row['prompt']}
金标答案：{row['label']}

只返回 JSON：{{"L1":"<候选大域>","L2":"<候选叶子学科>","reason":"<一句话>"}}"""
    last_raw = ""
    for attempt in range(1, attempts + 1):
        last_raw = model_api.generate(prompt, model=model, temperature=0.0, max_tokens=256)
        obj = parse_json(last_raw)
        pair = (str(obj.get("L1", "")).strip(), str(obj.get("L2", "")).strip())
        if pair in candidates:
            return {
                "id": row["id"], "round": round_no, "model": model,
                "L1": pair[0], "L2": pair[1],
                "cat_type": {"L1": pair[0], "L2": pair[1]},
                "reason": str(obj.get("reason", "")).strip()[:300],
                "attempt": attempt, "status": "ok", "raw": last_raw[:1000],
            }
        prompt += f"\n\n你上一次返回 `{pair[0]}/{pair[1]}`，不在候选中。只能原样选择上述 {len(candidates)} 项之一。"
        time.sleep(0.5 * attempt)
    return {
        "id": row["id"], "round": round_no, "model": model,
        "status": "error", "attempt": attempts, "raw": last_raw[:1000],
    }


def load_latest(path: Path):
    latest = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            latest[(row.get("id"), row.get("model"))] = row
    return latest


def append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.round < 1:
        raise SystemExit("round 必须 >= 1")
    rows = input_details(args.round)
    votes_path, summary_path = paths(args.round)
    latest = load_latest(votes_path)
    tasks = []
    for row in rows:
        for model in MODELS:
            if latest.get((row["id"], model), {}).get("status") != "ok":
                tasks.append((row, model))
    print(
        f"round={args.round} tie_questions={len(rows)} total={len(rows)*len(MODELS)} "
        f"cached_ok={len(rows)*len(MODELS)-len(tasks)} pending={len(tasks)}",
        flush=True,
    )
    if tasks:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(classify, row, model, args.round): (row, model)
                for row, model in tasks
            }
            done = 0
            for future in as_completed(futures):
                result = future.result()
                append(votes_path, result)
                latest[(result["id"], result["model"])] = result
                done += 1
                if done % 20 == 0 or done == len(tasks):
                    print(f"completed={done}/{len(tasks)}", flush=True)
    invalid = [
        (row["id"], model) for row in rows for model in MODELS
        if latest.get((row["id"], model), {}).get("status") != "ok"
    ]
    if invalid:
        raise SystemExit(f"仍有 {len(invalid)} 个无效结果；重跑续跑")
    details = []
    strength = collections.Counter()
    for row in rows:
        votes = [(latest[(row["id"], model)]["L1"], latest[(row["id"], model)]["L2"]) for model in MODELS]
        counts = collections.Counter(votes)
        max_votes = max(counts.values())
        winners = sorted(pair for pair, count in counts.items() if count == max_votes)
        strength[max_votes] += 1
        details.append({
            "id": row["id"], "prompt": row["prompt"], "label": row["label"],
            "round": args.round,
            "prior_winners": row["winners"],
            "per_model": {model: latest[(row["id"], model)]["cat_type"] for model in MODELS},
            "vote_counts": [
                {"cat_type": {"L1": p[0], "L2": p[1]}, "votes": c}
                for p, c in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            ],
            "max_votes": max_votes,
            "winners": [{"L1": p[0], "L2": p[1]} for p in winners],
            "is_tie": len(winners) > 1,
            "new_cat_type": {"L1": winners[0][0], "L2": winners[0][1]} if len(winners) == 1 else None,
        })
    payload = {
        "round": args.round, "models": MODELS, "question_count": len(rows),
        "complete_vote_count": len(rows) * len(MODELS),
        "vote_strength": {str(k): v for k, v in sorted(strength.items())},
        "tie_count": sum(row["is_tie"] for row in details), "details": details,
    }
    tmp = summary_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(summary_path)
    print(json.dumps({k: payload[k] for k in ("round", "question_count", "vote_strength", "tie_count")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
