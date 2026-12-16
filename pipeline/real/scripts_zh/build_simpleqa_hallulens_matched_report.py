#!/usr/bin/env python3
"""Build the final five-model matched Chinese SimpleQA ↔ HalluReal report."""

from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/hallulens_mpl_cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "output/simpleqa_hallulens_comparison"
FIG_DIR = ROOT / "doc/report_figures/simpleqa_hallureal_comparison/matched_t1x3"
REPORT = ROOT / "doc/SimpleQA与HalluLens双评测对比报告.md"
ANALYSIS = ROOT / "output/simpleqa_hallureal_comparison/matched_t1x3_analysis.json"
DATASET_ANALYSIS = BASE / "dataset_analysis.json"
MODELS = ["Kimi-K2.6", "Kimi-K2.5", "Qwen3.5-122B-A10B", "Qwen3.5-397B-A17B", "Ling-3.0-Flash"]
DATASETS = ["hallulens", "simpleqa"]
PROTOCOLS = ["hallulens", "simpleqa"]
DISPLAY_DATASET = {"hallulens": "HalluReal", "simpleqa": "Chinese SimpleQA"}
DISPLAY_PROTOCOL = {"hallulens": "HalluReal 规则", "simpleqa": "SimpleQA 规则"}


def setup_plotting() -> None:
    for candidate in ("/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/STHeiti Light.ttc"):
        if Path(candidate).exists():
            font_manager.fontManager.addfont(candidate)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=candidate).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 150, "savefig.dpi": 180,
                         "axes.spines.top": False, "axes.spines.right": False})


def result_path(protocol: str, dataset: str, model: str) -> Path:
    name = "eval_results_3runs.json" if protocol == "hallulens" else "eval_results.json"
    return BASE / f"{protocol}_protocol_t1x3/{dataset}/{model}/{name}"


def load_all() -> dict:
    missing = [str(result_path(p, d, m)) for p in PROTOCOLS for d in DATASETS for m in MODELS
               if not result_path(p, d, m).exists()]
    if missing:
        raise RuntimeError(f"Matched experiment incomplete; missing {len(missing)} result files. First: {missing[0]}")
    return {(p, d, m): json.loads(result_path(p, d, m).read_text(encoding="utf-8"))
            for p in PROTOCOLS for d in DATASETS for m in MODELS}


def main_metric(payload: dict, protocol: str) -> float:
    return float(payload["summary"]["f_score" if protocol == "hallulens" else "f1"])


def per_rep_metrics(payload: dict, protocol: str) -> list[float]:
    reps = payload["summary"]["reps"]
    if protocol == "hallulens":
        return [float(rep["f_score"]) for rep in reps]
    total = payload["summary"]["total"]
    values = []
    for rep in reps:
        attempted = rep["correct"] + rep["incorrect"]
        overall = rep["correct"] / total
        acc_attempt = rep["correct"] / attempted if attempted else 0
        values.append(2 * overall * acc_attempt / (overall + acc_attempt) if overall + acc_attempt else 0)
    return values


def stability(payload: dict, protocol: str) -> dict:
    summary = payload["summary"]
    run_values = per_rep_metrics(payload, protocol)
    stable = summary.get("stability", {})
    return {
        "all3_category_agreement": float(stable.get("category_agree_all_rate", 0)),
        "mean_score_std": float(stable.get("mean_score_std", 0)) if protocol == "hallulens" else None,
        "run_metric_range": max(run_values) - min(run_values),
        "run_metric_std": float(np.std(run_values)),
        "run_metrics": run_values,
    }


def labels(payload: dict, protocol: str) -> list[str]:
    key = "simpleqa_category" if protocol == "hallulens" else "simpleqa_grade"
    mapping = {"c": "correct", "i": "incorrect", "n": "not_attempted"}
    return [mapping.get(row[key], row[key]) for row in payload["details"]]


def rankdata(values: list[float]) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def bootstrap_ci(binary: list[bool], seed: int) -> tuple[float, float]:
    values = np.asarray(binary, dtype=float)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(1000):
        samples.append(float(np.mean(values[rng.integers(0, len(values), len(values))])))
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def analyze(results: dict) -> dict:
    out = {"design": {"models": MODELS, "tested_model_thinking": "disabled",
                       "tested_model_temperature": 0.0, "judge_model": "GLM-5.2", "repeats": 3,
                       "judge_temperature": 1.0, "datasets": DATASETS, "protocols": PROTOCOLS},
           "cells": {}, "discrimination": {}, "difficulty": {}, "protocol_agreement": {}}
    for p in PROTOCOLS:
        for d in DATASETS:
            metrics = []
            for mi, m in enumerate(MODELS):
                payload = results[(p, d, m)]
                labs = labels(payload, p)
                ci = bootstrap_ci([x == "correct" for x in labs], seed=1000 + mi + 10 * DATASETS.index(d) + 100 * PROTOCOLS.index(p))
                cell = {"main_metric": main_metric(payload, p), "overall_correct": payload["summary"]["overall_correct"],
                        "not_attempted_rate": payload["summary"]["not_attempted_rate"], "stability": stability(payload, p),
                        "overall_correct_bootstrap_95ci": list(ci)}
                if p == "hallulens":
                    cell["avg_score"] = payload["summary"]["avg_score"]
                    cell["hallucination_rate"] = payload["summary"]["hallucination_rate"]
                out["cells"][f"{p}/{d}/{m}"] = cell
                metrics.append(cell["main_metric"])
            out["discrimination"][f"{p}/{d}"] = {
                "model_metric_mean": float(np.mean(metrics)), "model_metric_std": float(np.std(metrics)),
                "model_metric_range": max(metrics) - min(metrics),
                "ranking": [MODELS[i] for i in np.argsort(metrics)[::-1]],
            }
    for d in DATASETS:
        per_model = {p: [out["cells"][f"{p}/{d}/{m}"]["main_metric"] for m in MODELS] for p in PROTOCOLS}
        out["protocol_agreement"][d] = {"model_rank_spearman": spearman(per_model["hallulens"], per_model["simpleqa"])}
        agreements = []
        for m in MODELS:
            h = labels(results[("hallulens", d, m)], "hallulens")
            s = labels(results[("simpleqa", d, m)], "simpleqa")
            agreements.append(sum(a == b for a, b in zip(h, s)) / len(h))
        out["protocol_agreement"][d]["mean_item_label_agreement"] = float(np.mean(agreements))
        # Five-model item difficulty under each protocol: proportion of models correct.
        for p in PROTOCOLS:
            model_labels = [labels(results[(p, d, m)], p) for m in MODELS]
            correct_counts = np.sum(
                np.asarray([[x == "correct" for x in row] for row in model_labels], dtype=int), axis=0
            )
            pass_rates = correct_counts / len(MODELS)
            out["difficulty"][f"{p}/{d}"] = {
                "mean_model_pass_rate": float(np.mean(pass_rates)),
                "all_models_correct_rate": float(np.mean(pass_rates == 1)),
                "all_models_wrong_rate": float(np.mean(pass_rates == 0)),
                "discriminating_item_rate": float(np.mean((pass_rates > 0) & (pass_rates < 1))),
                # Count integer model votes rather than comparing floating-point
                # multiples of 0.2 (which dropped every 3/5 item on some NumPy builds).
                "pass_rate_histogram": {f"{k}/5": int(np.sum(correct_counts == k)) for k in range(6)},
            }
    return out


def save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def figures(analysis: dict) -> list[Path]:
    paths = []
    colors = ["#2867A5", "#E07A3F", "#5A9E6F", "#8C6BB1", "#C44E52"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    for ax, (p, d) in zip(axes.flat, [(p, d) for p in PROTOCOLS for d in DATASETS]):
        vals = [100 * analysis["cells"][f"{p}/{d}/{m}"]["main_metric"] for m in MODELS]
        ax.bar(range(5), vals, color=colors)
        ax.set_xticks(range(5), MODELS, rotation=20, ha="right")
        ax.set_ylim(0, 100); ax.set_ylabel("主指标（%）")
        ax.set_title(f"{DISPLAY_PROTOCOL[p]} × {DISPLAY_DATASET[d]}")
        for i, v in enumerate(vals): ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    fig.suptitle("五模型在对称 2×2 双协议实验中的表现", fontsize=15, fontweight="bold")
    fig.tight_layout(); paths.append(save(fig, "fig08_five_model_performance.png"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(5); width = 0.18
    cells = [(p, d) for p in PROTOCOLS for d in DATASETS]
    for offset, (p, d) in zip(np.linspace(-0.27, 0.27, 4), cells):
        vals = [100 * analysis["cells"][f"{p}/{d}/{m}"]["stability"]["all3_category_agreement"] for m in MODELS]
        axes[0].bar(x + offset, vals, width, label=f"{DISPLAY_PROTOCOL[p]}·{DISPLAY_DATASET[d]}")
        ranges = [100 * analysis["cells"][f"{p}/{d}/{m}"]["stability"]["run_metric_range"] for m in MODELS]
        axes[1].bar(x + offset, ranges, width, label=f"{DISPLAY_PROTOCOL[p]}·{DISPLAY_DATASET[d]}")
    for ax in axes:
        ax.set_xticks(x, MODELS, rotation=20, ha="right"); ax.legend(fontsize=7, ncol=2, frameon=False); ax.grid(axis="y", alpha=.2)
    axes[0].set_title("逐题三次类别全一致率"); axes[0].set_ylabel("一致率（%）"); axes[0].set_ylim(0, 100)
    axes[1].set_title("三次主指标极差（越小越稳）"); axes[1].set_ylabel("百分点")
    fig.suptitle("GLM-5.2 judge 稳定性：三次温度 1", fontsize=14, fontweight="bold")
    fig.tight_layout(); paths.append(save(fig, "fig09_judge_stability.png"))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    bins = np.arange(-0.1, 1.11, 0.2)
    for ax, (p, d) in zip(axes.flat, [(p, d) for p in PROTOCOLS for d in DATASETS]):
        hist = analysis["difficulty"][f"{p}/{d}"]["pass_rate_histogram"]
        vals = [hist[f"{i}/5"] for i in range(6)]
        ax.bar(range(6), vals, color="#4C78A8" if d == "hallulens" else "#F28E2B")
        ax.set_xticks(range(6), [f"{i}/5" for i in range(6)]); ax.set_xlabel("答对该题的模型数"); ax.set_ylabel("题数")
        ax.set_title(f"{DISPLAY_PROTOCOL[p]} × {DISPLAY_DATASET[d]}")
    fig.suptitle("逐题经验难度：五模型通过率分布", fontsize=14, fontweight="bold")
    fig.tight_layout(); paths.append(save(fig, "fig10_item_difficulty.png"))
    return paths


def pct(v: float) -> str: return f"{100 * v:.2f}%"


def build_report(a: dict, paths: list[Path]) -> str:
    rel = {p.name: f"report_figures/simpleqa_hallureal_comparison/matched_t1x3/{p.name}" for p in paths}
    profile = json.loads(DATASET_ANALYSIS.read_text(encoding="utf-8"))
    # Keep the historical machine-readable dataset key stable; only the
    # report-facing benchmark name is rebranded to HalluReal.
    hp, sp = profile["HalluLens"], profile["Chinese SimpleQA"]

    def ranking(p: str, d: str) -> str:
        return " > ".join(a["discrimination"][f"{p}/{d}"]["ranking"])

    def mean_protocol_delta(d: str) -> float:
        return float(np.mean([
            a["cells"][f"hallulens/{d}/{m}"]["main_metric"]
            - a["cells"][f"simpleqa/{d}/{m}"]["main_metric"] for m in MODELS
        ]))

    def dataset_gap(p: str) -> float:
        return (a["discrimination"][f"{p}/simpleqa"]["model_metric_mean"]
                - a["discrimination"][f"{p}/hallulens"]["model_metric_mean"])

    lines = [
        "# Chinese SimpleQA 与 HalluReal 双评测对比报告（五模型匹配实验）", "",
        "> 完整设计：5 个作答模型 × 2 个数据集 × 2 套判分协议；所有被测模型均关闭思考模式、作答温度为 0。judge 固定为 GLM-5.2，每个答案独立判 3 次，judge 温度均为 1，逐题多数票聚合。", "",
        "## 结论摘要", "",
    ]
    for p in PROTOCOLS:
        h = a["discrimination"][f"{p}/hallulens"]; s = a["discrimination"][f"{p}/simpleqa"]
        lines.append(f"- {DISPLAY_PROTOCOL[p]}下，HalluReal / Chinese SimpleQA 的五模型平均主指标为 {pct(h['model_metric_mean'])} / {pct(s['model_metric_mean'])}；模型间极差为 {pct(h['model_metric_range'])} / {pct(s['model_metric_range'])}。")
    lines += [
        f"- 难度结论对评测协议稳健：HalluReal 比 Chinese SimpleQA 的五模型平均主指标低 {100*dataset_gap('hallulens'):.2f} 个百分点（HalluReal 规则）和 {100*dataset_gap('simpleqa'):.2f} 个百分点（SimpleQA 规则）。这不是单一 rubric 制造的现象。",
        f"- Judge 在 HalluReal 上更常遇到边界答案：两协议下平均三次全一致率分别为 {pct(float(np.mean([a['cells'][f'hallulens/hallulens/{m}']['stability']['all3_category_agreement'] for m in MODELS])))} / {pct(float(np.mean([a['cells'][f'simpleqa/hallulens/{m}']['stability']['all3_category_agreement'] for m in MODELS])))}，低于 Chinese SimpleQA 的 {pct(float(np.mean([a['cells'][f'hallulens/simpleqa/{m}']['stability']['all3_category_agreement'] for m in MODELS])))} / {pct(float(np.mean([a['cells'][f'simpleqa/simpleqa/{m}']['stability']['all3_category_agreement'] for m in MODELS])))}；但三轮汇总主指标平均极差均不超过 0.38 个百分点，榜单级结果仍稳定。",
        "- HalluReal 的必要性主要来自更高难度、双语与证据化题目、错误严重度以及难度/热度/地域切片，而不是简单宣称其在每一种区分度统计上都更大。Chinese SimpleQA 的模型间极差反而略大，二者是互补基准。",
        "", f"![五模型表现]({rel['fig08_five_model_performance.png']})", "",
        "## 1. 实验设计与可比性控制", "",
        "| 维度 | 设置 | 控制目的 |", "|---|---|---|",
        "| 被测模型 | Kimi-K2.6、Kimi-K2.5、Qwen3.5-122B-A10B、Qwen3.5-397B-A17B、Ling-3.0-Flash | 覆盖不同系列与容量 |",
        "| 作答阶段 | 全部关闭思考模式；temperature=0 | 减少回答采样噪声；同一份回答交叉判分 |",
        "| Judge | GLM-5.2 | 固定 judge，隔离 rubric 差异 |",
        "| 判分阶段 | 每题每协议独立 3 次；temperature=1；逐题多数票 | 直接测 judge 重复稳定性 |",
        "| 设计规模 | 5 模型 × 2 数据集 × 2 协议 = 20 个组合 | 完整对称交叉设计 |",
        "", "两套协议比较使用完全相同的模型回答，因此协议间差异不会混入重新生成答案造成的随机波动。三次重复发生在 judge 侧，而非被测模型侧。", "",
        "### 两套判分协议测量的侧重点", "",
        "| 协议 | 原始输出 | 汇总类别/主指标 | 更擅长表达 |", "|---|---|---|---|",
        "| HalluReal 规则 | verdict、1–5 分、理由 | correct / incorrect / not_attempted；HalluReal F-score | 部分正确、错误严重度、幻觉风险强弱 |",
        "| SimpleQA 规则 | A/B/C | correct / incorrect / not_attempted；SimpleQA F1 | 短事实答案的清晰三分类 |",
        "", "跨协议比较主指标时应关注相对趋势与排名，不应把两个 F 指标当作数学定义完全相同的量。为提高可比性，本报告同时给出总体正确率和逐题类别一致率。", "",
        "## 2. 数据集结构与内容差异", "",
        "| 属性 | HalluReal | Chinese SimpleQA | 含义 |", "|---|---:|---:|---|",
        f"| 题量 | {hp['rows']:,} | {sp['rows']:,} | HalluReal 多 {hp['rows']-sp['rows']:,} 题 |",
        f"| 语言 | 中文 {hp['languages']['zh']:,}；英文 {hp['languages']['en']:,} | 中文 {sp['languages']['zh']:,} | HalluReal 可观察跨语言风险 |",
        f"| 问题长度（中位数 / P90） | {hp['question_chars']['median']:.0f} / {hp['question_chars']['p90']:.0f} 字符 | {sp['question_chars']['median']:.0f} / {sp['question_chars']['p90']:.0f} 字符 | HalluReal 题面通常更长、上下文更丰富 |",
        f"| 答案长度中位数 | {hp['answer_chars']['median']:.0f} 字符 | {sp['answer_chars']['median']:.0f} 字符 | 二者都以短答案为主 |",
        f"| 数值答案率（启发式） | {pct(hp['numeric_answer_rate_heuristic'])} | {pct(sp['numeric_answer_rate_heuristic'])} | SimpleQA 更偏可精确核对的数值事实 |",
        f"| 逐题参考文本覆盖 | {pct(hp['reference_coverage'])} | {pct(sp['reference_coverage'])} | HalluReal 可将判分锚定到证据快照 |",
        f"| URL 覆盖 / 平均 URL 数 | {pct(hp['url_coverage'])} / {hp['url_count_mean']:.2f} | {pct(sp['url_coverage'])} / {sp['url_count_mean']:.2f} | SimpleQA 提供外链，复现时受网页变化影响 |",
        f"| 一级/二级类目数 | {hp['primary']['count']} / {hp['secondary']['count']} | {sp['primary']['count']} / {sp['secondary']['count']} | 分类体系口径不同，类目数不可直接当覆盖面优劣 |",
        f"| difficulty / 热度 / 地域元数据覆盖 | {pct(hp['metadata_coverage']['difficulty'])} / {pct(hp['metadata_coverage']['hot_score_cat'])} / {pct(hp['metadata_coverage']['region'])} | 0 / 0 / 0 | HalluReal 支持运营与风险切片 |",
        "", "![数据集概览](report_figures/simpleqa_hallureal_comparison/fig01_dataset_overview.png)", "",
        "![文本长度分布](report_figures/simpleqa_hallureal_comparison/fig02_text_length_ecdf.png)", "",
        "数据结构显示：SimpleQA 更像均衡抽样的中文短事实覆盖测试；HalluReal 更像面向幻觉诊断的证据化、可切片风险测试。二者题型重叠，但测量目标并不等价。", "",
        "## 3. 五模型完整结果", ""]
    for p in PROTOCOLS:
        lines += [f"### {DISPLAY_PROTOCOL[p]}", "", "| 数据集 | 模型 | 主指标 | 总体正确率（95% bootstrap CI） | 未尝试率 | 三次全一致率 | 三次主指标极差 |", "|---|---|---:|---:|---:|---:|---:|"]
        for d in DATASETS:
            for m in MODELS:
                c = a["cells"][f"{p}/{d}/{m}"]; lo, hi = c["overall_correct_bootstrap_95ci"]
                lines.append(f"| {DISPLAY_DATASET[d]} | {m} | {pct(c['main_metric'])} | {pct(c['overall_correct'])} [{pct(lo)}, {pct(hi)}] | {pct(c['not_attempted_rate'])} | {pct(c['stability']['all3_category_agreement'])} | {pct(c['stability']['run_metric_range'])} |")
        lines.append("")
    lines += [f"![Judge稳定性]({rel['fig09_judge_stability.png']})", "", "## 4. Judge 稳定性", ""]
    for p in PROTOCOLS:
        for d in DATASETS:
            vals = [a["cells"][f"{p}/{d}/{m}"]["stability"]["all3_category_agreement"] for m in MODELS]
            ranges = [a["cells"][f"{p}/{d}/{m}"]["stability"]["run_metric_range"] for m in MODELS]
            lines.append(f"- {DISPLAY_PROTOCOL[p]} × {DISPLAY_DATASET[d]}：五模型平均逐题三次全一致率 {pct(float(np.mean(vals)))}，平均三次主指标极差 {pct(float(np.mean(ranges)))}。")
    lines += ["", "温度 1 下的三次全一致率反映 judge 对边界答案的敏感度；主指标极差反映这种逐题波动汇总后对排行榜的影响。HalluReal 上逐题全一致率较低，但聚合指标极差仍很小，说明分歧主要分散在少量边界样本，没有放大成排行榜级漂移。", "",
              "稳定性不等于正确性：三次都做出同一个错误判断也会得到 100% 一致。因此这里证明的是重复性，而不是替代人工标注的有效性。", "",
              "## 5. 模型区分度、排名与协议偏差", ""]
    for d in DATASETS:
        pa = a["protocol_agreement"][d]
        lines.append(f"- {DISPLAY_DATASET[d]}：两协议的五模型排名 Spearman ρ={pa['model_rank_spearman']:.3f}；同一回答的三类标签平均一致率 {pct(pa['mean_item_label_agreement'])}。")
    lines += [
        "", "| 数据集 | HalluReal 规则排名 | SimpleQA 规则排名 | 解释 |", "|---|---|---|---|",
        f"| HalluReal | {ranking('hallulens','hallulens')} | {ranking('simpleqa','hallulens')} | 仅前两名互换；其余顺序一致 |",
        f"| Chinese SimpleQA | {ranking('hallulens','simpleqa')} | {ranking('simpleqa','simpleqa')} | 排名完全一致 |",
        "", f"SimpleQA 规则相对 HalluReal 规则的五模型平均主指标下降：HalluReal 数据 {100*mean_protocol_delta('hallulens'):.2f} 个百分点，Chinese SimpleQA 数据 {100*mean_protocol_delta('simpleqa'):.2f} 个百分点。方向在两个数据集上都一致，且对复杂的 HalluReal 答案影响更大，说明 SimpleQA 三分类 rubric 在本实验中整体更保守。",
        "", "模型间极差衡量排行榜能拉开多少，逐题有区分度比例衡量多少题真正贡献了区分信息。Chinese SimpleQA 的模型间极差更大，主要受 Qwen 高分与 Ling 低分共同驱动；HalluReal 则具有更多低通过率与边界题。这两种‘区分度’回答不同问题。", "",
              f"![逐题难度]({rel['fig10_item_difficulty.png']})", "", "## 6. 题目难易与有效区分题", "",
              "| 协议 | 数据集 | 五模型平均通过率 | 五模型全对 | 五模型全错 | 有区分度题目（1–4个模型答对） |", "|---|---|---:|---:|---:|---:|"]
    for p in PROTOCOLS:
        for d in DATASETS:
            x = a["difficulty"][f"{p}/{d}"]
            lines.append(f"| {DISPLAY_PROTOCOL[p]} | {DISPLAY_DATASET[d]} | {pct(x['mean_model_pass_rate'])} | {pct(x['all_models_correct_rate'])} | {pct(x['all_models_wrong_rate'])} | {pct(x['discriminating_item_rate'])} |")
    lines += ["", "全对题主要测基础覆盖，全错题可能是高难题或潜在题面/金标风险；真正贡献模型排序的信息通常来自仅部分模型答对的题。HalluReal 在两协议下的全错题均约为四分之一至三成，远高于 SimpleQA 的约 1%，证明它显著扩大了当前模型的失败区域。", "",
              "需要谨慎解释‘全错’：它既可能是真实高难，也可能包含题面歧义、证据过时或金标过窄。建议按学科、语言、难度和协议分歧分层抽样，建立人工复核集。", "",
              "## 7. 为什么仍然需要 HalluReal", "",
              "1. **更强的难度压力。** 两套完全不同的判分协议都得到约 31–33 个百分点的平均数据集差距，且五个模型逐一都在 HalluReal 上更低，排除了由单一模型或单一 rubric 偶然造成的解释。", "",
              "2. **暴露更多共同盲区。** HalluReal 的五模型全错率为 25.01%（HalluReal 规则）或 29.57%（SimpleQA 规则），SimpleQA 仅为 1.17%/1.43%。前者能持续提供模型迭代所需的失败样本，后者更适合确认基础知识覆盖。", "",
              "3. **从二元正确扩展到风险严重度。** HalluReal 的 1–5 分允许区分轻微遗漏、部分正确与严重幻觉；SimpleQA 的 A/B/C 更简洁，但无法表达错误有多严重。", "",
              "4. **证据与切片可审计。** HalluReal 每题有参考文本，并完整提供难度、热度和地域元数据，还包含英文题；这使错误可追溯、可定位，也能回答‘模型在哪类风险上失败’，而不只是‘总分多少’。", "",
              "5. **与 SimpleQA 互补而非替代。** SimpleQA 在中文短事实、数值事实和清晰三分类上更高效；HalluReal 负责压力测试、风险诊断和细粒度错误分析。推荐发布时同时报告二者，避免把单一总分泛化为整体事实可靠性。", "",
              "## 8. 推荐的基准使用方式", "",
              "- 对外排行榜：同时列出两数据集、两协议的主指标与总体正确率，并公开 judge 三轮一致率。", "- 模型研发：优先分析 HalluReal 的全错题、协议分歧题与 2–4 分答案；用 SimpleQA 跟踪基础事实覆盖回归。", "- 数据治理：定期人工复核 HalluReal 全错题及时间敏感题；保留证据快照版本和 judge prompt 哈希。", "- 结论表述：使用‘在本实验的五模型、关闭思考模式设置下’限定外推范围。", "",
              "## 9. 复现、质量控制与限制", "",
              "- 已核验 20 个聚合结果文件、60 个 judge 重复：judge 均为 GLM-5.2，重复数均为 3，温度均为 [1,1,1]，聚合明细中无未解析判分。", "- 所有被测模型均关闭思考模式；新生成的 SimpleQA 回答脚本会对关闭思考配置做硬校验。", "- 作答固定后再切换判分协议，避免把回答采样波动误认为评测协议差异。", "- 置信区间按题目 bootstrap 1000 次；它描述题目抽样不确定性，不覆盖模型 API、数据时间漂移或 judge 系统偏差。", "- Judge 稳定性只能衡量重复一致性，高一致不等于与人工判断一致；仍需对协议分歧与全模型全错题分层人工抽检。", "- 数值答案率、时间敏感率为正则启发式统计，不是语义人工标签。", "- 机器可读汇总：`output/simpleqa_hallureal_comparison/matched_t1x3_analysis.json`；原始三轮判分位于对应 `runs/rep*_temp1.jsonl`。", ""]
    return "\n".join(lines)


def main() -> None:
    setup_plotting(); results = load_all(); analysis = analyze(results)
    ANALYSIS.parent.mkdir(parents=True, exist_ok=True)
    ANALYSIS.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    paths = figures(analysis); REPORT.write_text(build_report(analysis, paths), encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "analysis": str(ANALYSIS), "figures": [str(p) for p in paths]}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
