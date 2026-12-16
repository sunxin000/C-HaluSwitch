#!/usr/bin/env python3
"""合并首轮与两轮并列复投，生成每题唯一的最终五模型投票分类。"""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "output/zh/hallureal_cat_type_vote_0825"
INPUT = ROOT / "data/HalluReal_cat_type复核更正_0825.csv"
OUTPUT = RUN_DIR / "final_vote_summary.json"


def pair(obj):
    return obj["L1"], obj["L2"]


def main():
    base = json.loads((RUN_DIR / "summary.json").read_text(encoding="utf-8"))
    round1 = json.loads((RUN_DIR / "runoff_round1_summary.json").read_text(encoding="utf-8"))
    round2 = json.loads((RUN_DIR / "runoff_round2_summary.json").read_text(encoding="utf-8"))
    round1_by_id = {r["id"]: r for r in round1["details"]}
    round2_by_id = {r["id"]: r for r in round2["details"]}
    with INPUT.open(encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))
    source_by_prompt = {r["prompt"]: r for r in source}
    if len(source) != 176 or len(source_by_prompt) != 176:
        raise RuntimeError("源 CSV 应含 176 个唯一 prompt")

    final = []
    resolution = collections.Counter()
    for row in base["details"]:
        chosen = row.get("new_cat_type")
        stage = "first_ballot"
        winning_votes = row["max_votes"]
        if row["is_tie"]:
            runoff1 = round1_by_id[row["id"]]
            chosen = runoff1.get("new_cat_type")
            stage = "runoff_round1"
            winning_votes = runoff1["max_votes"]
            if runoff1["is_tie"]:
                runoff2 = round2_by_id[row["id"]]
                chosen = runoff2["new_cat_type"]
                stage = "runoff_round2"
                winning_votes = runoff2["max_votes"]
        if not chosen:
            raise RuntimeError(f"题目仍无唯一胜者：{row['id']}")
        src = source_by_prompt[row["prompt"]]
        ori = json.loads(src["ori_cat_type"])
        previous = json.loads(src["new_cat_type"])
        final.append({
            "id": row["id"], "prompt": row["prompt"], "label": row["label"],
            "ori_cat_type": ori, "previous_new_cat_type": previous,
            "new_cat_type": chosen, "resolution_stage": stage,
            "winning_votes": winning_votes,
            "changed_from_previous": pair(chosen) != pair(previous),
            "same_as_ori": pair(chosen) == pair(ori),
        })
        resolution[stage] += 1

    if len(final) != 176 or len({r["id"] for r in final}) != 176:
        raise RuntimeError("最终结果应为 176 个唯一题目")
    payload = {
        "models": base["models"],
        "taxonomy_leaf_count": base["taxonomy_leaf_count"],
        "question_count": len(final),
        "initial_vote_count": base["complete_vote_count"],
        "runoff_vote_count": round1["complete_vote_count"] + round2["complete_vote_count"],
        "resolution_stage": dict(resolution),
        "changed_from_previous_count": sum(r["changed_from_previous"] for r in final),
        "same_as_ori_count": sum(r["same_as_ori"] for r in final),
        "details": final,
    }
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(OUTPUT)
    print(json.dumps({k: v for k, v in payload.items() if k != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
