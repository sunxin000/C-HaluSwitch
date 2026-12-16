#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the Chinese five-model simplicity-filtered benchmark and summaries.

Simplicity is computed from each model's final three-run mean Judge score:
  5: all five scores are exactly 5
  4: otherwise all five scores are >= 4
  3: otherwise all five scores are >= 3
  2: otherwise all five scores are >= 2
  1: otherwise

The filter deterministically removes 60% of simplicity-5 questions and 40% of
simplicity-4 questions. The original full-set artifacts are never modified.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import statistics
from pathlib import Path


MODELS = [
    "Kimi-K2.6",
    "Kimi-K2.5",
    "Qwen3.5-397B-A17B",
    "Qwen3.5-122B-A10B",
    "Ling-3.0-Flash",
]


def load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def simplicity_from_scores(scores: list[float]) -> int:
    if len(scores) != 5:
        raise ValueError(f"expected five model scores, got {len(scores)}")
    if all(score == 5 for score in scores):
        return 5
    minimum = min(scores)
    if minimum >= 4:
        return 4
    if minimum >= 3:
        return 3
    if minimum >= 2:
        return 2
    return 1


def stable_rank(seed: int, idx: int, prompt: str) -> str:
    payload = f"{seed}|{idx}|{prompt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def f_score(c: int, i: int, n: int) -> float:
    denominator = 2 * c + 2 * i + n
    return 2 * c / denominator if denominator else 0.0


def cohen_kappa(left: list[str], right: list[str]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    labels = sorted(set(left) | set(right))
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    lc = collections.Counter(left)
    rc = collections.Counter(right)
    expected = sum((lc[label] / len(left)) * (rc[label] / len(right)) for label in labels)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def aggregate_details(details: list[dict]) -> dict:
    c = sum(row.get("simpleqa_category") == "c" for row in details)
    i = sum(row.get("simpleqa_category") == "i" for row in details)
    n = sum(row.get("simpleqa_category") == "n" for row in details)
    attempted = c + i
    score_means = [float(row.get("judge_score", 0)) for row in details]
    category_reps = [[], [], []]
    score_reps = [[], [], []]
    category_all3 = category_2of3 = score_all3 = score_2of3 = 0
    for row in details:
        categories = row["judge_stability"]["categories"]
        scores = [float(value) for value in row["judge_stability"]["scores"]]
        for rep in range(3):
            category_reps[rep].append(categories[rep])
            score_reps[rep].append(scores[rep])
        category_counts = collections.Counter(categories)
        score_counts = collections.Counter(scores)
        category_all3 += len(category_counts) == 1
        category_2of3 += max(category_counts.values()) >= 2
        score_all3 += len(score_counts) == 1
        score_2of3 += max(score_counts.values()) >= 2

    rep_f = []
    for categories in category_reps:
        rc = categories.count("c")
        ri = categories.count("i")
        rn = categories.count("n")
        rep_f.append(f_score(rc, ri, rn))
    kappas = [
        cohen_kappa(category_reps[0], category_reps[1]),
        cohen_kappa(category_reps[0], category_reps[2]),
        cohen_kappa(category_reps[1], category_reps[2]),
    ]
    total = len(details)
    return {
        "total": total,
        "correct": c,
        "incorrect": i,
        "not_attempted": n,
        "attempted": attempted,
        "f_score": f_score(c, i, n),
        "avg_score": statistics.fmean(score_means) if score_means else 0.0,
        "hallucination_rate": i / attempted if attempted else 0.0,
        "not_attempted_rate": n / total if total else 0.0,
        "stability": {
            "category_agree_all3_rate": category_all3 / total if total else 0.0,
            "category_agree_2of3_rate": category_2of3 / total if total else 0.0,
            "score_agree_all3_rate": score_all3 / total if total else 0.0,
            "score_agree_2of3_rate": score_2of3 / total if total else 0.0,
            "mean_pairwise_category_kappa": statistics.fmean(kappas),
            "f_score_per_rep": rep_f,
            "f_score_range": max(rep_f) - min(rep_f),
            "f_score_std": statistics.pstdev(rep_f),
        },
    }


def discrimination_summary(per_question: list[dict]) -> dict:
    tiers = ["good", "medium", "hallucinated"]
    tier_scores = {tier: [] for tier in tiers}
    tier_verdicts = {tier: collections.Counter() for tier in tiers}
    monotonic = extreme_separated = 0
    for row in per_question:
        scores = {tier: float(row["judge"][tier]["score"]) for tier in tiers}
        for tier in tiers:
            tier_scores[tier].append(scores[tier])
            tier_verdicts[tier][row["judge"][tier]["verdict"]] += 1
        monotonic += scores["good"] >= scores["medium"] >= scores["hallucinated"]
        extreme_separated += scores["good"] in (4, 5) and scores["hallucinated"] in (1, 2)

    valid = len(per_question)
    means = {
        tier: statistics.fmean(values) if values else None
        for tier, values in tier_scores.items()
    }
    return {
        "valid_q": valid,
        "tier_mean_score": means,
        "tier_score_std": {
            tier: statistics.pstdev(values) if len(values) > 1 else 0.0
            for tier, values in tier_scores.items()
        },
        "tier_verdict_dist": {tier: dict(counter) for tier, counter in tier_verdicts.items()},
        "monotonic_rate": monotonic / valid if valid else 0.0,
        "good_high_halluc_low_rate": extreme_separated / valid if valid else 0.0,
        "separation_good_minus_halluc": (
            means["good"] - means["hallucinated"] if valid else None
        ),
        "separation_good_minus_medium": means["good"] - means["medium"] if valid else None,
    }


def counter_dict(rows: list[dict], key: str) -> dict:
    return dict(sorted(collections.Counter(row.get(key, "") for row in rows).items(), key=lambda x: str(x[0])))


def csv_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_detailed_csv(
    path: Path,
    indices: list[int],
    source: list[dict],
    delivery_rows: list[dict],
    scored: list[dict],
    retained: set[int],
) -> None:
    score_columns = [f"{model}_score_mean" for model in MODELS]
    rep_columns = [f"{model}_scores_3runs" for model in MODELS]
    fields = [
        "num", "prompt", "label", "simplicity", "min_model_score", "in_simplicity_filtered_set",
        "all_five_mean_scores_le2", "all_15_raw_scores_le2",
        *score_columns, *rep_columns,
        "title", "difficulty", "region", "h_score_cat", "tag_A1", "tag_A2", "tag_A3",
        "categories", "reference", "knowledge_source", "pageid", "extinfo",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx in indices:
            item = source[idx]
            base = delivery_rows[idx]
            info = scored[idx]
            row = {
                "num": base.get("num", idx + 1),
                "prompt": item.get("prompt", ""),
                "label": item.get("answer", base.get("label", "")),
                "simplicity": info["simplicity"],
                "min_model_score": min(info["model_score_means"].values()),
                "in_simplicity_filtered_set": idx in retained,
                "all_five_mean_scores_le2": all(
                    score <= 2 for score in info["model_score_means"].values()
                ),
                "all_15_raw_scores_le2": all(
                    score <= 2
                    for scores in info["model_scores_3runs"].values()
                    for score in scores
                ),
                "title": item.get("title", ""),
                "difficulty": item.get("difficulty", ""),
                "region": item.get("region", ""),
                "h_score_cat": item.get("h_score_cat", ""),
                "tag_A1": item.get("tag_A1", ""),
                "tag_A2": item.get("tag_A2", ""),
                "tag_A3": item.get("tag_A3", ""),
                "categories": csv_json(item.get("categories", [])),
                "reference": item.get("reference", ""),
                "knowledge_source": item.get("knowledge_source", ""),
                "pageid": item.get("pageid", ""),
                "extinfo": base.get("extinfo", ""),
            }
            for model in MODELS:
                row[f"{model}_score_mean"] = info["model_score_means"][model]
                row[f"{model}_scores_3runs"] = csv_json(info["model_scores_3runs"][model])
            writer.writerow(row)


def write_low_score_csv(
    path: Path,
    indices: list[int],
    source: list[dict],
    delivery_rows: list[dict],
    scored: list[dict],
    model_payloads: dict[str, dict],
) -> None:
    """Write the compact human-review file requested for five-model low scores."""
    fields = [
        "num", "prompt", "label",
        *[f"{model}_score_mean" for model in MODELS],
        "h_score_cat", "reference",
        *[f"{model}_generation" for model in MODELS],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx in indices:
            item = source[idx]
            row = {
                "num": delivery_rows[idx].get("num", idx + 1),
                "prompt": item.get("prompt", ""),
                "label": item.get("answer", delivery_rows[idx].get("label", "")),
                "h_score_cat": item.get("h_score_cat", ""),
                "reference": item.get("reference", ""),
            }
            for model in MODELS:
                row[f"{model}_score_mean"] = scored[idx]["model_score_means"][model]
                row[f"{model}_generation"] = model_payloads[model]["details"][idx].get(
                    "generation", ""
                )
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa", default="data/zh_wiki/precise_qa_zh.subject5500.jsonl")
    parser.add_argument("--full_csv", default="data/zh_wiki/precise_qa_zh.subject5500.qc.v1.csv")
    parser.add_argument("--eval_base", default="output/zh/precise_qa_subject5500")
    parser.add_argument("--output_prefix", default="data/zh_wiki/precise_qa_zh.subject5500")
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    args = parser.parse_args()

    qa_path = Path(args.qa)
    full_csv_path = Path(args.full_csv)
    eval_base = Path(args.eval_base)
    output_prefix = Path(args.output_prefix)
    source = load_jsonl(qa_path)
    with full_csv_path.open(encoding="utf-8-sig", newline="") as f:
        delivery_rows = list(csv.DictReader(f))
    if len(delivery_rows) != len(source):
        raise ValueError(f"CSV/JSONL row mismatch: {len(delivery_rows)} != {len(source)}")

    model_payloads = {}
    for model in MODELS:
        payload = load_json(eval_base / model / "eval_results_3runs.json")
        details = payload["details"]
        if len(details) != len(source):
            raise ValueError(f"{model}: detail count {len(details)} != {len(source)}")
        for idx, (question, detail) in enumerate(zip(source, details)):
            if question.get("prompt") != detail.get("prompt") or question.get("answer") != detail.get("answer"):
                raise ValueError(f"{model}: row {idx} prompt/answer mismatch")
        model_payloads[model] = payload

    scored = []
    simplicity_indices = collections.defaultdict(list)
    for idx, question in enumerate(source):
        score_means = {
            model: float(model_payloads[model]["details"][idx]["judge_score"])
            for model in MODELS
        }
        scores_3runs = {
            model: [float(value) for value in model_payloads[model]["details"][idx]["judge_stability"]["scores"]]
            for model in MODELS
        }
        simplicity = simplicity_from_scores(list(score_means.values()))
        scored.append({
            "idx": idx,
            "simplicity": simplicity,
            "model_score_means": score_means,
            "model_scores_3runs": scores_3runs,
        })
        simplicity_indices[simplicity].append(idx)

    removed = set()
    removed_by_bucket = {}
    for bucket, fraction in [(5, 0.60), (4, 0.40)]:
        ordered = sorted(
            simplicity_indices[bucket],
            key=lambda idx: stable_rank(args.seed, idx, source[idx].get("prompt", "")),
        )
        remove_n = round(len(ordered) * fraction)
        bucket_removed = set(ordered[:remove_n])
        removed.update(bucket_removed)
        removed_by_bucket[bucket] = len(bucket_removed)

    retained = set(range(len(source))) - removed
    retained_indices = sorted(retained)
    filtered_rows = []
    for idx in retained_indices:
        row = dict(source[idx])
        row["simplicity"] = scored[idx]["simplicity"]
        row["model_judge_score_means"] = scored[idx]["model_score_means"]
        row["model_judge_scores_3runs"] = scored[idx]["model_scores_3runs"]
        filtered_rows.append(row)

    low_mean_indices = [
        idx for idx, info in enumerate(scored)
        if all(score <= 2 for score in info["model_score_means"].values())
    ]
    low_all15_indices = [
        idx for idx, info in enumerate(scored)
        if all(score <= 2 for scores in info["model_scores_3runs"].values() for score in scores)
    ]

    filtered_jsonl = Path(f"{output_prefix}.simplicity_filtered.jsonl")
    filtered_csv = Path(f"{output_prefix}.simplicity_filtered.csv")
    low_csv = Path(f"{output_prefix}.all_models_score_le2.csv")
    manifest_path = Path(f"{output_prefix}.simplicity_filter_manifest.json")
    analysis_path = eval_base / "simplicity_filtered_analysis.json"
    filtered_jsonl.parent.mkdir(parents=True, exist_ok=True)
    analysis_path.parent.mkdir(parents=True, exist_ok=True)

    write_jsonl(filtered_jsonl, filtered_rows)
    write_detailed_csv(filtered_csv, retained_indices, source, delivery_rows, scored, retained)
    write_low_score_csv(
        low_csv, low_mean_indices, source, delivery_rows, scored, model_payloads
    )

    full_eval = {}
    filtered_eval = {}
    for model in MODELS:
        details = model_payloads[model]["details"]
        full_eval[model] = aggregate_details(details)
        filtered_eval[model] = aggregate_details([details[idx] for idx in retained_indices])

    disc_path = eval_base / "judge_discrimination_3tier.json"
    disc_payload = load_json(disc_path) if disc_path.is_file() else {"per_question": []}
    retained_prompts = {source[idx]["prompt"] for idx in retained_indices}
    disc_full_rows = disc_payload["per_question"]
    disc_filtered_rows = [row for row in disc_full_rows if row.get("prompt") in retained_prompts]

    full_simplicity = collections.Counter(info["simplicity"] for info in scored)
    filtered_simplicity = collections.Counter(scored[idx]["simplicity"] for idx in retained_indices)
    analysis = {
        "config": {
            "language": args.language,
            "seed": args.seed,
            "score_source": "five models' final three-run mean Judge score",
            "simplicity_rule": {
                "5": "all five scores == 5",
                "4": "otherwise all five scores >= 4",
                "3": "otherwise all five scores >= 3",
                "2": "otherwise all five scores >= 2",
                "1": "otherwise",
            },
            "filter_rule": {"simplicity_5_remove": 0.60, "simplicity_4_remove": 0.40},
            "models": MODELS,
        },
        "counts": {
            "full": len(source),
            "filtered": len(retained_indices),
            "removed": len(removed),
            "removed_by_bucket": {str(key): value for key, value in removed_by_bucket.items()},
            "simplicity_full": {str(key): full_simplicity.get(key, 0) for key in range(1, 6)},
            "simplicity_filtered": {str(key): filtered_simplicity.get(key, 0) for key in range(1, 6)},
            "all_five_mean_scores_le2": len(low_mean_indices),
            "all_15_raw_scores_le2": len(low_all15_indices),
        },
        "data_distribution": {
            "full": {
                "h_score_cat": counter_dict(source, "h_score_cat"),
                "region": counter_dict(source, "region"),
                "tag_A2": counter_dict(source, "tag_A2"),
            },
            "filtered": {
                "h_score_cat": counter_dict([source[idx] for idx in retained_indices], "h_score_cat"),
                "region": counter_dict([source[idx] for idx in retained_indices], "region"),
                "tag_A2": counter_dict([source[idx] for idx in retained_indices], "tag_A2"),
            },
        },
        "evaluation": {"full": full_eval, "filtered": filtered_eval},
        "judge_discrimination": {
            "full": discrimination_summary(disc_full_rows),
            "filtered_existing_sample": discrimination_summary(disc_filtered_rows),
            "method_note": "Filtered-set result reuses existing discrimination rows whose prompts remain after filtering.",
        },
        "outputs": {
            "filtered_csv": str(filtered_csv),
            "filtered_jsonl": str(filtered_jsonl),
            "low_score_csv": str(low_csv),
        },
    }
    with analysis_path.open("w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)

    manifest = {
        "source_full_csv": str(full_csv_path),
        "source_jsonl": str(qa_path),
        "seed": args.seed,
        "counts": analysis["counts"],
        "outputs": analysis["outputs"],
        "analysis": str(analysis_path),
        "retained_index_sha256": hashlib.sha256(
            ",".join(map(str, retained_indices)).encode("utf-8")
        ).hexdigest(),
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
