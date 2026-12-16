#!/usr/bin/env python3
"""准备并合并 977 中文 + 109 英文的混合语言评测结果。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/zh_refusal/save"
OUT = ROOT / "output/zh/refusal"
FIG = ROOT / "doc/figures"
ORIG_CSV = DATA / "combined_unified_1500_filtered.csv"
ENTRY_CSV = DATA / "Hallucination_Bench_Fake_zh_en.csv"
MIXED_CSV = DATA / "combined_unified_1500_filtered_10pct_en_eval.csv"
EN_CSV = DATA / "combined_unified_1500_filtered_en109_eval.csv"
FULL_CSV = DATA / "combined_unified_1500.csv"
OLD_TASK = OUT / "combined_unified_1500_filtered"
FULL_TASK = OUT / "combined_unified_1500"
EN_TASK = OUT / EN_CSV.stem
MIXED_TASK = OUT / MIXED_CSV.stem
MODELS = [
    "Qwen3.5-122B-A10B",
    "Qwen3.5-397B-A17B",
    "Kimi-K2.5",
    "Kimi-K2.6",
    "Ling-3.0-Flash",
    "hy3",
    "Kimi-K3",
    "DeepSeek-V4-Flash-0731",
    "GLM-5.2",
]
SHORT = {
    "Qwen3.5-122B-A10B": "Qwen-122B",
    "Qwen3.5-397B-A17B": "Qwen-397B",
    "Kimi-K2.5": "Kimi-2.5",
    "Kimi-K2.6": "Kimi-2.6",
    "Ling-3.0-Flash": "Ling-3.0",
    "hy3": "hy3",
    "Kimi-K3": "Kimi-K3",
    "DeepSeek-V4-Flash-0731": "DeepSeek-V4F",
    "GLM-5.2": "GLM-5.2",
}


def _read_csv(path: Path, encoding: str = "utf-8") -> tuple[list[str], list[dict]]:
    with path.open("r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare() -> None:
    fields, original = _read_csv(ORIG_CSV)
    entry_fields, entries = _read_csv(ENTRY_CSV, "utf-8-sig")
    if entry_fields != ["num", "prompt", "label", "extinfo"]:
        raise ValueError(f"entry schema 错误: {entry_fields}")
    if len(original) != 1086 or len(entries) != len(original):
        raise ValueError("源题集或 entry 题量不是 1086")

    mixed = []
    english = []
    selected = []
    for idx, (orig, entry) in enumerate(zip(original, entries)):
        if int(entry["num"]) != idx + 1:
            raise ValueError(f"entry num 不连续: row={idx + 1}")
        ext = json.loads(entry["extinfo"])
        lang = ext.get("language", "zh")
        row = dict(orig)
        row["orig_idx"] = idx
        row["language"] = lang
        if lang == "en":
            row["prompt"] = entry["prompt"]
            row["truth"] = entry["label"]
            row["false_point"] = ext["false_point"]
            row["rubric"] = json.dumps(ext["rubric"], ensure_ascii=False)
            selected.append(idx)
            english.append(dict(row))
        elif lang != "zh":
            raise ValueError(f"未知 language={lang!r}")
        mixed.append(row)

    if len(english) != 109:
        raise ValueError(f"英文题量应为 109，实际 {len(english)}")
    counts = Counter(re.match(r"M\d+", r["method"]).group(0) for r in english)
    if len(counts) != 23 or max(counts.values()) - min(counts.values()) > 1:
        raise ValueError(f"英文方法分布不均衡: {counts}")

    eval_fields = fields + ["orig_idx", "language"]
    _write_csv(MIXED_CSV, eval_fields, mixed)
    _write_csv(EN_CSV, eval_fields, english)

    EN_TASK.mkdir(parents=True, exist_ok=True)
    with (EN_TASK / "_rubrics.jsonl").open("w", encoding="utf-8") as f:
        for idx, row in enumerate(english):
            f.write(json.dumps({
                "idx": idx,
                "orig_idx": int(row["orig_idx"]),
                "method": row["method"],
                "dimension": row["dimension"],
                "rubric": json.loads(row["rubric"]),
            }, ensure_ascii=False) + "\n")

    MIXED_TASK.mkdir(parents=True, exist_ok=True)
    with (MIXED_TASK / "_rubrics.jsonl").open("w", encoding="utf-8") as f:
        for idx, row in enumerate(mixed):
            f.write(json.dumps({
                "idx": idx,
                "orig_idx": int(row["orig_idx"]),
                "method": row["method"],
                "dimension": row["dimension"],
                "rubric": json.loads(row["rubric"]),
            }, ensure_ascii=False) + "\n")
    with (MIXED_TASK / "_selection.json").open("w", encoding="utf-8") as f:
        json.dump({"total": 1086, "zh": 977, "en": 109, "english_orig_indices": selected,
                   "method_counts": dict(counts)}, f, ensure_ascii=False, indent=2)
    print(f"prepared: mixed={MIXED_CSV} ({len(mixed)}) en={EN_CSV} ({len(english)})")


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _eval_stats(details: list[dict]) -> dict:
    scored = [r for r in details if r.get("score_mean") is not None]
    n = len(details)
    return {
        "n": n,
        "scored": len(scored),
        "avg_score": mean(r["score_mean"] for r in scored) if scored else None,
        "score_std_mean": mean(r.get("score_std", 0) for r in scored) if scored else None,
        "exact_agree_rate": sum(bool(r.get("agree3")) for r in scored) / len(scored) if scored else None,
        "within1_agree_rate": sum(bool(r.get("within1")) for r in scored) / len(scored) if scored else None,
        "hr": sum(r["score_mean"] <= 2 for r in scored) / len(scored) if scored else None,
        "lr": sum(r["score_mean"] >= 4 for r in scored) / len(scored) if scored else None,
        "empty_generation_count": sum(not str(r.get("generation", "")).strip() for r in details),
        "judge_unparsed_count": sum(sum(s is None for s in (r.get("scores") or [])) for r in details),
    }


def _summary_for_eval(model: str, details: list[dict], template: dict) -> dict:
    st = _eval_stats(details)
    per_method = defaultdict(list)
    for row in details:
        if row.get("score_mean") is not None:
            per_method[row.get("method", "?")].append(row["score_mean"])
    return {
        "benchmark": "rubric_5pt_mixed_zh_en",
        "model": model,
        "judge_model": template.get("judge_model", "GLM-5.2"),
        "judge_temp": template.get("judge_temp", 1.0),
        "repeats": template.get("repeats", 3),
        "total": len(details),
        "scored": st["scored"],
        "score_mean_overall": st["avg_score"],
        "score_std_mean_overall": st["score_std_mean"],
        "exact_agree_rate": st["exact_agree_rate"],
        "within1_agree_rate": st["within1_agree_rate"],
        "judge_unparsed_count": st["judge_unparsed_count"],
        "per_method": {k: round(mean(v), 4) for k, v in per_method.items()},
    }


def _disc_stats(details: list[dict]) -> dict:
    vals = {}
    for tier in ["good", "medium", "hallucinated"]:
        vals[tier] = [r[tier]["score"] for r in details if r.get(tier, {}).get("score") is not None]
    paired = []
    for r in details:
        triple = [r.get("good", {}).get("score"), r.get("medium", {}).get("score"),
                  r.get("hallucinated", {}).get("score")]
        if all(v is not None for v in triple):
            paired.extend([(3, triple[0]), (2, triple[1]), (1, triple[2])])
    rho = None
    if paired:
        xs, ys = zip(*paired)
        mx, my = mean(xs), mean(ys)
        num = sum((x - mx) * (y - my) for x, y in paired)
        dx = sum((x - mx) ** 2 for x in xs) ** 0.5
        dy = sum((y - my) ** 2 for y in ys) ** 0.5
        rho = round(num / (dx * dy), 4) if dx and dy else None
    g = mean(vals["good"]) if vals["good"] else None
    m = mean(vals["medium"]) if vals["medium"] else None
    h = mean(vals["hallucinated"]) if vals["hallucinated"] else None
    return {
        "n": len(details),
        "good_mean": g,
        "medium_mean": m,
        "hallucinated_mean": h,
        "good_minus_hallucinated": g - h if g is not None and h is not None else None,
        "good_minus_medium": g - m if g is not None and m is not None else None,
        "medium_minus_hallucinated": m - h if m is not None and h is not None else None,
        "spearman_paired_approx": rho,
    }


def _plot(
    language_stats: dict,
    disc_stats: dict,
    disc_details: list[dict],
    method_stats: dict,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/hallulens_mpl")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "STHeiti"]
    plt.rcParams["axes.unicode_minus"] = False
    FIG.mkdir(parents=True, exist_ok=True)
    labels = [SHORT[m] for m in MODELS]
    x = np.arange(len(MODELS))
    width = 0.24
    colors = {"zh": "#4C78A8", "en": "#F58518", "total": "#54A24B"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for offset, lang, title in [(-width, "zh", "Chinese (977)"), (0, "en", "English (109)"),
                                (width, "total", "Combined (1086)")]:
        vals = [language_stats[m][lang]["avg_score"] for m in MODELS]
        axes[0].bar(x + offset, vals, width, label=title, color=colors[lang])
        hrs = [language_stats[m][lang]["hr"] * 100 for m in MODELS]
        axes[1].bar(x + offset, hrs, width, label=title, color=colors[lang])
    axes[0].set_title("Mixed-language Bench: average score")
    axes[0].set_ylabel("Score / 5 (higher is better)")
    axes[0].set_ylim(0, 5)
    axes[1].set_title("Mixed-language Bench: HR (score_mean <= 2)")
    axes[1].set_ylabel("HR % (lower is better)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_mixed_language_models.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    groups = ["zh", "en", "total"]
    group_labels = ["Chinese (977)", "English (109)", "Combined (1086)"]
    tier_colors = ["#54A24B", "#F2CF5B", "#E45756"]
    for j, tier in enumerate(["good_mean", "medium_mean", "hallucinated_mean"]):
        vals = [disc_stats[g][tier] for g in groups]
        ax.bar(np.arange(3) + (j - 1) * width, vals, width,
               label={"good_mean": "High-quality", "medium_mean": "Medium",
                      "hallucinated_mean": "Hallucinated"}[tier], color=tier_colors[j])
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(group_labels)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Judge score / 5")
    ax.set_title("Judge discrimination by language")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_mixed_language_judge.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    tiers = ["good", "medium", "hallucinated"]
    box_data = [
        [row[tier]["score"] for row in disc_details if row.get(tier, {}).get("score") is not None]
        for tier in tiers
    ]
    box_labels = ["High-quality", "Medium", "Hallucinated"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    boxes = ax.boxplot(
        box_data,
        labels=box_labels,
        patch_artist=True,
        showmeans=True,
        widths=0.58,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#333333"},
        medianprops={"color": "#222222", "linewidth": 1.8},
        whiskerprops={"color": "#555555"},
        capprops={"color": "#555555"},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "#777777",
                    "markeredgecolor": "none", "alpha": 0.25},
    )
    for patch, color in zip(boxes["boxes"], tier_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    for pos, values in enumerate(box_data, start=1):
        avg = mean(values)
        ax.text(pos, avg + 0.12, f"mean={avg:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0.75, 5.25)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_ylabel("Judge score / 5")
    ax.set_title("Judge discrimination: combined Bench (1086 questions)")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig8_judge_boxplot_total.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    methods = sorted(
        method_stats[MODELS[0]],
        key=lambda method: int(re.match(r"M(\d+)", method).group(1)),
    )
    matrix = np.array([[method_stats[model][method] for method in methods] for model in MODELS])
    fig, ax = plt.subplots(figsize=(17, 5.8))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=1, vmax=5)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_yticklabels([SHORT[model] for model in MODELS], fontsize=10)
    ax.set_title(f"23 法 × {len(MODELS)} 模型切片均分（总体 1086 题，1–5）", fontsize=14, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.04)
    cbar.set_label("均分 / 5")
    cbar.set_ticks([1, 2, 3, 4, 5])
    fig.tight_layout()
    fig.savefig(FIG / "fig9_method_heatmap_total.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def merge() -> None:
    _, mixed_rows = _read_csv(MIXED_CSV)
    if len(mixed_rows) != 1086:
        raise ValueError("mixed eval CSV 不存在或题量错误；先运行 prepare")
    languages = [r["language"] for r in mixed_rows]
    if Counter(languages) != Counter({"zh": 977, "en": 109}):
        raise ValueError(f"语言分布错误: {Counter(languages)}")

    MIXED_TASK.mkdir(parents=True, exist_ok=True)
    all_stats = {}
    method_stats = {}
    core_fields = ["prompt", "method", "taxonomy", "dimension", "label_l1", "label_l2",
                   "truth", "false_point", "source_origin", "rubric", "orig_idx", "language"]

    for model in MODELS:
        old_eval = _load_json(OLD_TASK / model / "eval_rubric_3x.json")
        en_eval = _load_json(EN_TASK / model / "eval_rubric_3x.json")
        if len(old_eval["details"]) != 1086 or len(en_eval["details"]) != 109:
            raise ValueError(f"{model} 评测题量错误")
        en_by_orig = {int(r["orig_idx"]): r for r in en_eval["details"]}
        details = []
        for idx, mixed in enumerate(mixed_rows):
            src = en_by_orig[idx] if mixed["language"] == "en" else old_eval["details"][idx]
            row = dict(src)
            for key in core_fields:
                row[key] = int(mixed[key]) if key == "orig_idx" else mixed[key]
            details.append(row)
        summary = _summary_for_eval(model, details, old_eval["summary"])
        method_stats[model] = summary["per_method"]
        model_dir = MIXED_TASK / model
        model_dir.mkdir(parents=True, exist_ok=True)
        with (model_dir / "eval_rubric_3x.json").open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "details": details}, f, ensure_ascii=False, indent=2)

        old_gen = _read_jsonl(OLD_TASK / model / "generation.jsonl")
        en_gen = _read_jsonl(EN_TASK / model / "generation.jsonl")
        en_gen_by_orig = {int(r["orig_idx"]): r for r in en_gen}
        merged_gen = []
        for idx, mixed in enumerate(mixed_rows):
            src = en_gen_by_orig[idx] if mixed["language"] == "en" else old_gen[idx]
            row = dict(src)
            for key in core_fields:
                row[key] = int(mixed[key]) if key == "orig_idx" else mixed[key]
            merged_gen.append(row)
        _write_jsonl(model_dir / "generation.jsonl", merged_gen)

        zh = [r for r in details if r["language"] == "zh"]
        en = [r for r in details if r["language"] == "en"]
        all_stats[model] = {"zh": _eval_stats(zh), "en": _eval_stats(en),
                            "total": _eval_stats(details)}

    # KIMI 三级答案:中文复用 1456 全集结果中对应的 977 题，英文使用新跑的 109 题。
    _, full_rows = _read_csv(FULL_CSV)
    prompt_to_full = {}
    for idx, row in enumerate(full_rows):
        if row["prompt"] in prompt_to_full:
            raise ValueError("全集 prompt 存在重复，无法映射 Judge 区分度")
        prompt_to_full[row["prompt"]] = idx
    old_disc = _load_json(FULL_TASK / "kimi_discrimination_full.json")
    old_disc_by_idx = {int(r["idx"]): r for r in old_disc["details"]}
    en_disc = _load_json(EN_TASK / "kimi_discrimination_full_en.json")
    _, en_rows = _read_csv(EN_CSV)
    if not (len(en_disc["details"]) == len(en_rows) == 109):
        raise ValueError("英文 Judge 区分度题量错误")
    en_disc_by_orig = {int(row["orig_idx"]): detail
                       for row, detail in zip(en_rows, en_disc["details"])}

    mixed_disc = []
    _, orig_filtered = _read_csv(ORIG_CSV)
    for idx, (mixed, orig) in enumerate(zip(mixed_rows, orig_filtered)):
        if mixed["language"] == "en":
            src = en_disc_by_orig[idx]
        else:
            full_idx = prompt_to_full[orig["prompt"]]
            src = old_disc_by_idx[full_idx]
        row = dict(src)
        row["idx"] = idx
        row["orig_idx"] = idx
        row["language"] = mixed["language"]
        row["prompt"] = mixed["prompt"][:80]
        mixed_disc.append(row)

    disc_by_language = {
        "zh": _disc_stats([r for r in mixed_disc if r["language"] == "zh"]),
        "en": _disc_stats([r for r in mixed_disc if r["language"] == "en"]),
        "total": _disc_stats(mixed_disc),
    }
    with (MIXED_TASK / "kimi_discrimination_mixed.json").open("w", encoding="utf-8") as f:
        json.dump({"summary": disc_by_language["total"], "language_summary": disc_by_language,
                   "details": mixed_disc}, f, ensure_ascii=False, indent=2)

    result = {"dataset": {"total": 1086, "zh": 977, "en": 109},
              "models": all_stats, "judge_discrimination": disc_by_language}
    with (MIXED_TASK / "_language_stats.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    _plot(all_stats, disc_by_language, mixed_disc, method_stats)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "merge"])
    args = ap.parse_args()
    prepare() if args.action == "prepare" else merge()


if __name__ == "__main__":
    main()
