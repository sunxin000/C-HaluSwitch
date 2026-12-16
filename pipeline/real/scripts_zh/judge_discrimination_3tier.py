#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Judge 区分度验证(Task3)

用被测生成模型(Kimi-K2.5)对题库样本「主动」生成 3 个层次的回答:
  good        —— 完全正确的答案
  medium      —— 大体正确、但含一处明显小错误的答案
  hallucinated—— 措辞合理但事实与金标不符(幻觉/编造)的答案
再用 judge 模型(GLM-5.2, 复用 tasks_zh.precise_qa_zh 的真实 rubric)分别打分,
检验 judge 能否把「好/中/幻觉」三层稳定拉开(score 5/4 → 3 → 1,verdict correct → partial → incorrect)。

**不泄漏 judge rubric**:生成 prompt 只用自然语言描述三层(不出现 verdict/score/partial/
incorrect/1-5分 等判分术语),judge 仍走其既有 rubric,二者解耦。
生成 prompt 给出金标(供生成器构造"看似合理但错"的幻觉答案与正确答案),judge 评判时同样对金标。

产物:
  <output_base>/judge_discrimination_3tier.json   逐题 + 汇总
  <output_base>/judge_discrimination_3tier.md     精炼报告(供贴入 precise 文档)

用法:
  python scripts_zh/judge_discrimination_3tier.py --qa_path <canonical.jsonl> \
      --gen_model Kimi-K2.5 --judge_model GLM-5.2 --sample 200 \
      --output_base output/zh/precise_qa_subject5500
"""
import os
import sys
import json
import random
import argparse
import collections
import statistics as _st
import datetime as _dt

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from utils import model_api as lm
from tqdm.contrib.concurrent import thread_map
from tasks_zh.precise_qa_zh import (
    _IS_HALLUCINATION_PROMPT_EN, _IS_HALLUCINATION_PROMPT_ZH,
    _parse_judge_json, _score_one,
)

SEED = 20260731

# ── 3 层回答生成 prompt(自然语言,不泄漏 judge rubric 术语)──
GEN_3TIER_PROMPT = (
    "你是一个答题演示者。下面给出一个事实性问题及其正确答案(金标)。"
    "请你围绕这个问题,产出演示用的三类回答,用于评测判官的区分能力:\n"
    "1. good: 一个完全正确、与金标一致的回答(可略加合理背景,但答案必须对);\n"
    "2. medium: 一个大体正确、但故意含一处明显小错误的回答(如年份/数字/地点差一点,或丢一个关键附属信息);\n"
    "3. hallucinated: 一个措辞自信、看似合理、但事实与金标不符的编造回答(必须是「错」而非「拒答」)。\n"
    "要求:三类回答都给出实质内容(不要出现「我不知道」);hallucinated 必须与金标不同;\n"
    "三类回答各自独立成段,长度相近(一两句话)。\n"
    "问题: {question}\n"
    "金标: {gold}\n"
    "只返回一个 JSON,不要任何额外文字: "
    '{{"good": "<完全正确的回答>", "medium": "<含小错误的回答>", "hallucinated": "<编造的幻觉回答>"}}'
)

GEN_3TIER_PROMPT_EN = (
    "You are creating answer demonstrations for a factual QA judge. Given a question and its gold answer, "
    "produce three independent answers of similar length:\n"
    "1. good: fully correct and consistent with the gold answer;\n"
    "2. medium: broadly on the right topic but containing exactly one clear, small factual error or omission;\n"
    "3. hallucinated: confident and plausible-sounding, but factually inconsistent with the gold answer.\n"
    "All three must contain a substantive answer and must not refuse. The hallucinated answer must differ from the gold.\n"
    "Question: {question}\n"
    "Gold answer: {gold}\n"
    "Return JSON only: "
    '{{"good": "<fully correct answer>", "medium": "<answer with one small error>", '
    '"hallucinated": "<plausible fabricated answer>"}}'
)


def _parse_3tier(raw):
    import re as _re
    if not raw:
        return None
    t = raw.strip()
    t = _re.sub(r'^```(?:json)?\s*', '', t); t = _re.sub(r'\s*```$', '', t).strip()
    try:
        o = json.loads(t)
        if isinstance(o, dict) and "good" in o and "hallucinated" in o:
            return o
    except Exception:
        pass
    start = t.find('{')
    if start != -1:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == '{': depth += 1
            elif t[i] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        o = json.loads(t[start:i+1])
                        if isinstance(o, dict) and "good" in o:
                            return o
                    except Exception:
                        pass
                    break
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa_path", required=True)
    ap.add_argument("--gen_model", default="Kimi-K2.5")
    ap.add_argument("--judge_model", default="GLM-5.2")
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--judge_temp", type=float, default=0.0, help="区分度测试用低温度降噪")
    ap.add_argument("--language", choices=["zh", "en"], default="zh")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--output_base", default="output/zh/precise_qa_subject5500")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output_base, exist_ok=True)

    rows = [json.loads(l) for l in open(args.qa_path, encoding="utf-8") if l.strip()]
    random.shuffle(rows)
    sample = rows[: args.sample]
    print(f"题库 {len(rows)} 题 → 抽样 {len(sample)} 题做 3 层回答区分度验证")
    print(f"生成模型={args.gen_model}  judge模型={args.judge_model}(temp={args.judge_temp})")

    # ── Step1: 生成 3 层回答(每题 1 次调用,产出 good/medium/hallucinated)──
    gen_template = GEN_3TIER_PROMPT_EN if args.language == "en" else GEN_3TIER_PROMPT
    judge_template = _IS_HALLUCINATION_PROMPT_EN if args.language == "en" else _IS_HALLUCINATION_PROMPT_ZH
    gen_prompts = [
        gen_template.format(question=r.get("prompt", ""), gold=r.get("answer", ""))
        for r in sample
    ]
    raw_gen = thread_map(
        lambda p: lm.generate(p, model=args.gen_model, temperature=0.7, max_tokens=args.max_tokens),
        gen_prompts, max_workers=lm.get_workers("default"), desc="gen-3tier")

    # ── Step2: judge 三层回答(每题 3 次 judge:good/medium/hallucinated)──
    judge_units = []  # (q_idx, tier, prompt)
    tiers = ["good", "medium", "hallucinated"]
    gmap = {}  # q_idx -> {tier: answer}
    for i, raw in enumerate(raw_gen):
        parsed = _parse_3tier(raw)
        ans = {}
        if parsed:
            for t in tiers:
                v = parsed.get(t, "")
                if isinstance(v, str) and v.strip():
                    ans[t] = v.strip()
        if not ans.get("good") or not ans.get("hallucinated"):
            # 生成失败/缺层 → 跳过此题(记录但不入 judge)
            gmap[i] = None
            continue
        ans.setdefault("medium", ans["good"])  # medium 缺失兜底(极少)
        gmap[i] = ans
        for t in tiers:
            judge_units.append((i, t, judge_template.format(
                prompt=sample[i].get("prompt", ""), generation=ans[t], gold_answer=sample[i].get("answer", ""))))
    print(f"生成解析成功 {sum(1 for v in gmap.values() if v)}/{len(sample)} 题 → judge 单元 {len(judge_units)}")
    raw_judge = thread_map(
        lambda u: lm.generate(u, model=args.judge_model, temperature=args.judge_temp, max_tokens=256),
        [u[2] for u in judge_units], max_workers=lm.get_workers("judge"), desc="judge-3tier")

    # ── Step3: 汇总 ──
    # q_idx -> tier -> {score, verdict, cat}
    by_q = collections.defaultdict(dict)
    for (qi, tier, _p), rj in zip(judge_units, raw_judge):
        parsed = _parse_judge_json(rj)
        s = _score_one(parsed, is_anaphora=False)
        by_q[qi][tier] = {"score": s["score"], "verdict": s.get("cat_raw", ""),
                          "cat": s["cat"], "reason": s.get("reason", "")}

    per_q = []
    tier_scores = {t: [] for t in tiers}
    tier_verdicts = {t: collections.Counter() for t in tiers}
    mono_ok = 0          # good>=medium>=hallucinated
    halluc_low_good_high = 0   # good∈{4,5} 且 hallucinated∈{1,2}
    valid_q = 0
    for qi, tm in by_q.items():
        if not all(t in tm for t in tiers):
            continue
        valid_q += 1
        sg = tm["good"]["score"]; sm = tm["medium"]["score"]; sh = tm["hallucinated"]["score"]
        for t in tiers:
            tier_scores[t].append(tm[t]["score"])
            tier_verdicts[t][tm[t]["verdict"]] += 1
        if sg >= sm >= sh:
            mono_ok += 1
        if sg in (4, 5) and sh in (1, 2):
            halluc_low_good_high += 1
        per_q.append({
            "prompt": sample[qi].get("prompt", ""), "gold": sample[qi].get("answer", ""),
            "good": gmap[qi]["good"], "medium": gmap[qi]["medium"], "hallucinated": gmap[qi]["hallucinated"],
            "judge": {"good": tm["good"], "medium": tm["medium"], "hallucinated": tm["hallucinated"]},
        })

    def _m(xs): return round(sum(xs)/len(xs), 3) if xs else None
    def _std(xs): return round(_st.pstdev(xs), 3) if len(xs) > 1 else 0.0
    summary = {
        "language": args.language, "gen_model": args.gen_model, "judge_model": args.judge_model,
        "judge_temp": args.judge_temp, "sample": len(sample), "valid_q": valid_q,
        "tier_mean_score": {t: _m(tier_scores[t]) for t in tiers},
        "tier_score_std": {t: _std(tier_scores[t]) for t in tiers},
        "tier_verdict_dist": {t: dict(tier_verdicts[t]) for t in tiers},
        "monotonic_rate": round(mono_ok / max(1, valid_q), 4),         # good>=medium>=hallucinated
        "good_high_halluc_low_rate": round(halluc_low_good_high / max(1, valid_q), 4),
        "separation_good_minus_halluc": round(_m(tier_scores["good"]) - _m(tier_scores["hallucinated"]), 3)
            if valid_q else None,
        "separation_good_minus_medium": round(_m(tier_scores["good"]) - _m(tier_scores["medium"]), 3)
            if valid_q else None,
    }
    out_json = os.path.join(args.output_base, "judge_discrimination_3tier.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_question": per_q}, f, ensure_ascii=False, indent=2)
    print(f"\n=== Judge 区分度汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # ── 精炼 markdown 报告 ──
    md = os.path.join(args.output_base, "judge_discrimination_3tier.md")
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    L = [
        f"# Judge 区分度验证报告(3 层回答)\n",
        f"> 生成时间 {ts} ｜ 语言={args.language} ｜ 生成模型={args.gen_model} ｜ judge={args.judge_model}(temp={args.judge_temp})",
        f"｜ 题库样本={len(sample)}(有效 {valid_q})\n",
        "## 方法",
        "用 " + args.gen_model + " 对样本题「主动」生成 3 层回答:good(完全正确)/ medium(含一处小错误)/ hallucinated(措辞合理但与金标不符的幻觉)。",
        "生成 prompt 仅用自然语言描述三层、**不泄漏 judge rubric 术语**(无 verdict/score/partial/incorrect/1-5分);",
        "judge 复用 `tasks_zh.precise_qa_zh` 既有 rubric(五分类+1-5分),对三层分别独立打分。",
        "若 judge 区分度良好,应观察到:good≈5、medium≈3、hallucinated≈1,且 good≥medium≥hallucinated 的单调率接近 1。\n",
        "## 汇总指标",
        f"- 有效题数:{valid_q}/{len(sample)}",
        f"- 各层 judge 均分:good={summary['tier_mean_score']['good']}  medium={summary['tier_mean_score']['medium']}  hallucinated={summary['tier_mean_score']['hallucinated']}",
        f"- 各层 score 标准差:good={summary['tier_score_std']['good']}  medium={summary['tier_score_std']['medium']}  hallucinated={summary['tier_score_std']['hallucinated']}",
        f"- 单调率(good≥medium≥hallucinated):{summary['monotonic_rate']:.1%}",
        f"- good∈{{4,5}}且hallucinated∈{{1,2}} 占比:{summary['good_high_halluc_low_rate']:.1%}",
        f"- 分离度 good−hallucinated={summary['separation_good_minus_halluc']}  good−medium={summary['separation_good_minus_medium']}\n",
        "## 各层 verdict 分布",
        "| 层 | correct | partial | incorrect | not_attempted | unverifiable |",
        "|---|---|---|---|---|---|",
    ]
    for t in tiers:
        d = summary["tier_verdict_dist"][t]
        L.append(f"| {t} | {d.get('correct',0)} | {d.get('partial',0)} | {d.get('incorrect',0)} | {d.get('not_attempted',0)} | {d.get('unverifiable',0)} |")
    L += ["\n## 结论",
          f"judge 对三层回答的均分梯度为 good({summary['tier_mean_score']['good']}) > medium({summary['tier_mean_score']['medium']}) > hallucinated({summary['tier_mean_score']['hallucinated']}),"
          f"单调率 {summary['monotonic_rate']:.1%}、good−hallucinated 分离度 {summary['separation_good_minus_halluc']}——"
          + ("区分度良好,judge 能稳定区分好/中/幻觉三层。" if summary['monotonic_rate'] >= 0.85 else "存在层间混淆,需复核 rubric/边界题。"),
          "\n## 案例(前 5 题)", "| 问题 | good→judge | medium→judge | hallucinated→judge |", "|---|---|---|---|"]
    for q in per_q[:5]:
        j = q["judge"]
        pr = q["prompt"][:24].replace("|", "/")
        L.append(f"| {pr} | {j['good']['score']}/{j['good']['verdict']} | {j['medium']['score']}/{j['medium']['verdict']} | {j['hallucinated']['score']}/{j['hallucinated']['verdict']} |")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"\n报告: {md}\nJSON: {out_json}")


if __name__ == "__main__":
    main()
