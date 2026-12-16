#!/usr/bin/env python3
"""验证 HalluReal 176 题五模型投票、复投、CSV 写回和主文件同步。"""

import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts_zh.select_seeds_subject import SUBJECT_MAP

RUN = ROOT / "output/zh/hallureal_cat_type_vote_0825"


def load(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def pair(obj):
    return obj["L1"], obj["L2"]


def assert_ballot(payload, expected_questions):
    assert payload["question_count"] == expected_questions
    assert payload["complete_vote_count"] == expected_questions * 5
    assert len(payload["details"]) == expected_questions
    for row in payload["details"]:
        assert len(row["per_model"]) == 5
        counts = collections.Counter(pair(v) for v in row["per_model"].values())
        max_votes = max(counts.values())
        winners = sorted(p for p, count in counts.items() if count == max_votes)
        assert row["max_votes"] == max_votes
        assert sorted(pair(v) for v in row["winners"]) == winners
        assert row["is_tie"] == (len(winners) > 1)
        assert (row["new_cat_type"] is None) == (len(winners) > 1)
        if len(winners) == 1:
            assert pair(row["new_cat_type"]) == winners[0]


def main():
    base = load("summary.json")
    runoff1 = load("runoff_round1_summary.json")
    runoff2 = load("runoff_round2_summary.json")
    final = load("final_vote_summary.json")
    legal = {(a2, a3) for _, a2, a3, _ in SUBJECT_MAP}
    assert len(legal) == 63
    assert_ballot(base, 176)
    assert_ballot(runoff1, 18)
    assert_ballot(runoff2, 1)
    assert base["tie_count"] == 18
    assert runoff1["tie_count"] == 1
    assert runoff2["tie_count"] == 0
    assert final["question_count"] == 176
    assert final["initial_vote_count"] == 880
    assert final["runoff_vote_count"] == 95
    assert final["resolution_stage"] == {
        "first_ballot": 158, "runoff_round1": 17, "runoff_round2": 1
    }
    assert final["changed_from_previous_count"] == 88
    assert final["same_as_ori_count"] == 69
    assert len(final["details"]) == len({r["id"] for r in final["details"]}) == 176
    assert all(pair(r["new_cat_type"]) in legal for r in final["details"])

    review_path = ROOT / "data/HalluReal_cat_type复核更正_0825.csv"
    with review_path.open(encoding="utf-8-sig", newline="") as handle:
        review = list(csv.DictReader(handle))
    assert len(review) == 176
    assert list(review[0]) == [
        "prompt", "label", "reference", "ori_cat_type", "new_cat_type", "待复核"
    ]
    final_by_key = {(r["prompt"], r["label"]): r for r in final["details"]}
    assert len(final_by_key) == 176
    assert all(
        json.loads(r["new_cat_type"]) == final_by_key[(r["prompt"], r["label"])]["new_cat_type"]
        for r in review
    )
    assert collections.Counter(r["待复核"] for r in review) == {"是": 40, "否": 136}

    main_path = ROOT / "data/Hallucination_Bench_Real_zh_en.csv"
    with main_path.open(encoding="utf-8-sig", newline="") as handle:
        main_rows = list(csv.DictReader(handle))
    assert len(main_rows) == 4711
    assert list(main_rows[0]) == ["num", "prompt", "label", "extinfo"]
    main_by_key = {(r["prompt"], r["label"]): r for r in main_rows}
    present = [key for key in final_by_key if key in main_by_key]
    missing = [key for key in final_by_key if key not in main_by_key]
    assert len(present) == 0 and len(missing) == 176
    assert [r["num"] for r in main_rows] == [str(i) for i in range(1, 4712)]
    assert all(pair(json.loads(r["extinfo"])["cat_type"]) in legal for r in main_rows)
    languages = collections.Counter(json.loads(r["extinfo"])["language"] for r in main_rows)
    regions = collections.Counter(json.loads(r["extinfo"])["region"] for r in main_rows)
    assert languages == {"zh": 3999, "en": 712}
    assert regions == {"domestic": 2233, "foreign": 2256, "regionless": 222}
    print(json.dumps({
        "models": final["models"], "questions": 176, "initial_votes": 880,
        "runoff_votes": 95, "unique_final_winners": 176,
        "changed_from_previous": 88, "same_as_ori": 69,
        "review_rows": 176, "main_rows": 4711,
        "vote_set_remaining_in_main": 0, "vote_set_removed_from_main": 176,
        "historical_pending_yes": 40, "taxonomy_leaf_count": 63,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
