#!/usr/bin/env python3
"""用五个模型对 HalluReal 质检判否的 176 题重新分类并保存可审计投票。

首轮只生成逐模型分类结果和汇总，不直接写回 CSV。所有请求可断点续跑；只有
176×5 个结果全部得到现行 63 学科树中的合法父子类别后，才生成 summary.json。
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import re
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

from scripts_zh.select_seeds_subject import SUBJECT_MAP  # noqa: E402
from utils import model_api  # noqa: E402

INPUT = ROOT / "data/HalluReal_cat_type复核更正_0825.csv"
OUTPUT_DIR = ROOT / "output/zh/hallureal_cat_type_vote_0825"
RESULTS = OUTPUT_DIR / "model_votes.jsonl"
SUMMARY = OUTPUT_DIR / "summary.json"
MODELS = [
    "GLM-5.2",
    "Kimi-K3",
    "Kimi-K2.6",
    "Hy3",
    "DeepSeek-V4-Flash-0731",
]
WRITE_LOCK = threading.Lock()


def taxonomy():
    pair_to_a1 = {(a2, a3): a1 for a1, a2, a3, _ in SUBJECT_MAP}
    leaf_to_pair = {a3: (a1, a2) for a1, a2, a3, _ in SUBJECT_MAP}
    tree = collections.OrderedDict()
    for _, a2, a3, _ in SUBJECT_MAP:
        tree.setdefault(a2, []).append(a3)
    tree_text = "\n".join(f"- {a2}: {'、'.join(leaves)}" for a2, leaves in tree.items())
    return pair_to_a1, leaf_to_pair, tree, tree_text


PAIR_TO_A1, LEAF_TO_PAIR, TREE, TREE_TEXT = taxonomy()

PROMPT = """你是知识问答基准的学科分类员。请只根据“问题+金标答案”判断题目实际考查的知识点，并从给定学科树中选择唯一最合适的 L1/L2。

【合法学科树：L1 > L2】
{tree}

【规则】
1. 只依据问题和金标答案，不依据词条标题、来源分类或参考资料。
2. 分类对象是问题实际考查的知识点，而不是题中实体通常所属的领域。
3. L1/L2 必须是上述树中的精确名称及合法父子组合。
4. 必须选择唯一类别；不要输出多个候选。

【问题】{question}
【金标答案】{answer}

只返回 JSON，不要附加文字：
{{"L1":"<大域>","L2":"<叶子学科>","confidence":"high|medium|low","reason":"<一句简短理由>"}}"""


def stable_id(question: str, answer: str) -> str:
    return hashlib.sha256(f"{question.strip()}\0{answer.strip()}".encode()).hexdigest()[:20]


def parse_json(raw: str) -> dict:
    if not raw:
        return {}
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.M).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def normalize(obj: dict):
    l1 = str(obj.get("L1", "")).strip()
    l2 = str(obj.get("L2", "")).strip()
    normalized_parent = False
    if (l1, l2) not in PAIR_TO_A1 and l2 in LEAF_TO_PAIR:
        _, l1 = LEAF_TO_PAIR[l2]
        normalized_parent = True
    if (l1, l2) not in PAIR_TO_A1:
        return None
    confidence = str(obj.get("confidence", "")).strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "unspecified"
    return l1, l2, confidence, normalized_parent


def classify(row: dict, model: str, attempts: int = 4) -> dict:
    question = row["prompt"].strip()
    answer = row["label"].strip()
    rid = stable_id(question, answer)
    prompt = PROMPT.format(tree=TREE_TEXT, question=question, answer=answer)
    last_raw = ""
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            last_raw = model_api.generate(
                prompt, model=model, temperature=0.0, max_tokens=384
            )
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            last_raw = ""
        obj = parse_json(last_raw)
        valid = normalize(obj)
        if valid:
            l1, l2, confidence, normalized_parent = valid
            return {
                "id": rid,
                "model": model,
                "prompt": question,
                "label": answer,
                "L1": l1,
                "L2": l2,
                "cat_type": {"L1": l1, "L2": l2},
                "confidence": confidence,
                "reason": str(obj.get("reason", "")).strip()[:300],
                "normalized_parent": normalized_parent,
                "attempt": attempt,
                "status": "ok",
                "raw": last_raw[:1000],
            }
        invalid_l1 = str(obj.get("L1", "")).strip()
        invalid_l2 = str(obj.get("L2", "")).strip()
        prompt = f"""你上一次返回的分类 `{invalid_l1}/{invalid_l2}` 不在合法学科树中，不能使用。
请重新判断问题实际考查的知识点，并且只能从下面列出的 63 个合法父子组合中选择一项。

【合法学科树：L1 > L2】
{TREE_TEXT}

问题：{question}
金标答案：{answer}

注意：询问毕业学校、学位、专业或教育经历通常考查“社会与制度/教育学”；
岩石、地质等知识在本体系中归“自然科学/地球科学”。不要创造“民俗学”“地质学”等树外类别。
只返回 JSON：{{"L1":"<合法大域>","L2":"<该大域下的合法叶子学科>","confidence":"high|medium|low","reason":"<一句话>"}}"""
        time.sleep(0.5 * attempt)
    return {
        "id": rid,
        "model": model,
        "prompt": question,
        "label": answer,
        "status": "error",
        "error": last_error or "无法解析为合法类别",
        "raw": last_raw[:1000],
        "attempt": attempts,
    }


def append_result(row: dict):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, RESULTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def load_latest():
    latest = {}
    if not RESULTS.exists():
        return latest
    with RESULTS.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            latest[(row.get("id"), row.get("model"))] = row
    return latest


def load_source(limit: int = 0):
    with INPUT.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 176:
        raise RuntimeError(f"源文件应为 176 题，实际 {len(rows)}")
    if len({r["prompt"] for r in rows}) != 176:
        raise RuntimeError("prompt 不唯一")
    return rows[:limit] if limit else rows


def build_summary(rows: list[dict], latest: dict, models: list[str]):
    details = []
    ties = []
    vote_strength = collections.Counter()
    for row in rows:
        rid = stable_id(row["prompt"], row["label"])
        votes = []
        per_model = {}
        for model in models:
            result = latest[(rid, model)]
            pair = (result["L1"], result["L2"])
            votes.append(pair)
            per_model[model] = result["cat_type"]
        counts = collections.Counter(votes)
        max_votes = max(counts.values())
        winners = sorted(pair for pair, count in counts.items() if count == max_votes)
        vote_strength[max_votes] += 1
        detail = {
            "id": rid,
            "prompt": row["prompt"],
            "label": row["label"],
            "ori_cat_type": json.loads(row["ori_cat_type"]),
            "previous_new_cat_type": json.loads(row["new_cat_type"]),
            "per_model": per_model,
            "vote_counts": [
                {"cat_type": {"L1": p[0], "L2": p[1]}, "votes": c}
                for p, c in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            ],
            "max_votes": max_votes,
            "winners": [{"L1": p[0], "L2": p[1]} for p in winners],
            "is_tie": len(winners) > 1,
            "new_cat_type": {"L1": winners[0][0], "L2": winners[0][1]} if len(winners) == 1 else None,
        }
        if detail["is_tie"]:
            ties.append(rid)
        details.append(detail)
    payload = {
        "input": str(INPUT),
        "models": models,
        "taxonomy_leaf_count": len(PAIR_TO_A1),
        "question_count": len(rows),
        "expected_vote_count": len(rows) * len(models),
        "complete_vote_count": len(rows) * len(models),
        "vote_strength": {str(k): v for k, v in sorted(vote_strength.items())},
        "tie_count": len(ties),
        "tie_ids": ties,
        "details": details,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SUMMARY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(SUMMARY)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--models", nargs="*", default=MODELS)
    args = parser.parse_args()
    unknown = [m for m in args.models if m not in MODELS]
    if unknown:
        raise SystemExit(f"不允许的模型：{unknown}")
    rows = load_source(args.limit)
    latest = load_latest()
    tasks = []
    for row in rows:
        rid = stable_id(row["prompt"], row["label"])
        for model in args.models:
            previous = latest.get((rid, model))
            if not previous or previous.get("status") != "ok":
                tasks.append((row, model))
    print(
        f"questions={len(rows)} models={len(args.models)} total={len(rows)*len(args.models)} "
        f"cached_ok={len(rows)*len(args.models)-len(tasks)} pending={len(tasks)} workers={args.workers}",
        flush=True,
    )
    completed = 0
    if tasks:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(classify, row, model): (row, model) for row, model in tasks}
            for future in as_completed(futures):
                result = future.result()
                append_result(result)
                latest[(result["id"], result["model"])] = result
                completed += 1
                if completed % 20 == 0 or completed == len(tasks):
                    errors = sum(r.get("status") != "ok" for r in latest.values())
                    print(f"completed={completed}/{len(tasks)} latest_errors={errors}", flush=True)
    expected = {
        (stable_id(row["prompt"], row["label"]), model)
        for row in rows for model in args.models
    }
    invalid = [key for key in expected if latest.get(key, {}).get("status") != "ok"]
    if invalid:
        raise SystemExit(f"仍有 {len(invalid)} 个无效/缺失结果；可重跑同一命令续跑")
    payload = build_summary(rows, latest, args.models)
    print(json.dumps({k: payload[k] for k in (
        "question_count", "complete_vote_count", "vote_strength", "tie_count"
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
