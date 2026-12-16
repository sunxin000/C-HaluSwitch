#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
英文 wiki 学科均衡 reference 种子源(2026-08-06)。

复用中文 select_seeds_100k 的设计,英文化:
  ① classify_subject_en(scripts_en.subject_map_en) 分 63 学科池;
  ② 每篇 extract_reference(language="en", a3_kws=英文A3关键词) 学科契合门控 +
     段落级 reference 抽取([120,800] 完整段,不掐头去尾);
  ③ h_score_cat normal 权重(σ=2.0)学科均衡配额;
  ④ 无 region 维度(英文源无 region 标注,不强行 6:2:2)。

输入: data/wiki_data/doc_goodwiki_h_score.jsonl(英文,44754 篇)
输出: data/wiki_data/seeds_en.jsonl(全量可用 ~2-3w) + logs/seed_en_<TS>.md
门控后唯一可用 < 10w(英文全量仅 4.4w),按 normal 学科均衡取到真实上限作种子源。

用法:
  python scripts_en/select_seeds_en.py
  python scripts_en/select_seeds_en.py --target 50000 --min_overlap 1
"""
import os
import sys
import json
import math
import random
import argparse
import collections
import datetime as _dt

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from scripts_en.subject_map_en import SUBJECT_MAP_EN, classify_subject_en, A3_ORDER_EN  # noqa: E402
from utils.ref_extract import extract_reference  # noqa: E402

SEED = 42

# 英文 A3 关键词集(学科契合门控):SUBJECT_MAP_EN 关键词 ∪ {A1/A2/A3 名}
A3_KEYWORDS_EN = {}
for a1, a2, a3, kws in SUBJECT_MAP_EN:
    ks = set(k.lower() for k in kws)
    for nm in (a1, a2, a3):
        for tok in nm.lower().replace("/", " ").replace("-", " ").split():
            if len(tok) >= 2:
                ks.add(tok)
    A3_KEYWORDS_EN[a3] = ks


def _normal_weights(sigma=2.0):
    xs = [math.exp(-((c - 4.5) ** 2) / (2 * sigma * sigma)) for c in range(10)]
    s = sum(xs)
    return [x / s for x in xs]


NORMAL_W = _normal_weights(2.0)


def _cat_targets(q_a3):
    """给定 A3 配额 q_a3,返回 cat -> 目标条数(normal 权重,无 region)。"""
    return {cat: int(round(q_a3 * NORMAL_W[cat])) for cat in range(10)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/wiki_data/doc_goodwiki_h_score.jsonl")
    ap.add_argument("--output", default="data/wiki_data/seeds_en.jsonl")
    ap.add_argument("--target", type=int, default=50000, help="设大以学科均衡取到真实上限")
    ap.add_argument("--min_ref_chars", type=int, default=120)
    ap.add_argument("--max_ref_chars", type=int, default=800)
    ap.add_argument("--min_overlap", type=int, default=1)
    args = ap.parse_args()

    random.seed(SEED)

    # 1. 流式分类 → 63 学科池
    print(f"分类 {args.input} ...")
    pools = collections.defaultdict(list)
    unmatched = 0
    n = 0
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n += 1
            a1, a2, a3 = classify_subject_en(r.get("categories", []))
            if a3 is None:
                unmatched += 1
                continue
            r["_A1"], r["_A2"], r["_A3"] = a1, a2, a3
            pools[a3].append(r)
    n_subj = len(pools)
    total_matched = sum(len(v) for v in pools.values())
    print(f"  读 {n} 篇 → 命中学科 {total_matched}({total_matched/n*100:.1f}%) 分布于 {n_subj}/63;未命中 {unmatched}")
    for a3 in pools:
        random.shuffle(pools[a3])

    # 2. 预门控:每篇 extract_reference(language=en, a3_kws) 学科契合门控 + 段落抽取
    print(f"  预门控(英文学科契合 min_overlap={args.min_overlap}, ref [{args.min_ref_chars},{args.max_ref_chars}])...")
    gate_checked = gate_rejected = 0
    buckets = {a3: collections.defaultdict(list) for a3 in A3_ORDER_EN}
    gated_total = {a3: 0 for a3 in A3_ORDER_EN}
    orig_total = {a3: 0 for a3 in A3_ORDER_EN}
    for a3 in A3_ORDER_EN:
        for r in pools.get(a3, []):
            orig_total[a3] += 1
            gate_checked += 1
            kws = A3_KEYWORDS_EN.get(a3)
            ok, ref = extract_reference(
                r.get("document", ""), a3_kws=kws,
                min_chars=args.min_ref_chars, max_chars=args.max_ref_chars,
                min_overlap=args.min_overlap, carry_first_sentence=True, language="en")
            if not ok:
                gate_rejected += 1
                continue
            rr = {k: v for k, v in r.items() if not k.startswith("_")}
            rr["tag_A1"] = r.get("_A1"); rr["tag_A2"] = r.get("_A2"); rr["tag_A3"] = r.get("_A3")
            rr["reference"] = ref
            cat = r.get("h_score_cat")
            buckets[a3][cat].append(rr)
            gated_total[a3] += 1
    print(f"  门控检查 {gate_checked} 弃 {gate_rejected} → 可用 {sum(gated_total.values())}")

    # 3. 学科等配额(None均衡):基于 gated_total 重分到 target(盈余吸收 shortfall)
    base = args.target // len(A3_ORDER_EN)
    remainder = args.target - base * len(A3_ORDER_EN)
    quota = {a3: base for a3 in A3_ORDER_EN}
    claimed = {a3: min(quota[a3], gated_total[a3]) for a3 in A3_ORDER_EN}
    shortfall = sum(quota[a3] - claimed[a3] for a3 in A3_ORDER_EN)
    surplus = [(a3, gated_total[a3] - quota[a3]) for a3 in A3_ORDER_EN if gated_total[a3] > quota[a3]]
    surplus.sort(key=lambda x: -x[1])
    for i in range(remainder):
        if i < len(surplus):
            claimed[surplus[i][0]] += 1
            surplus[i] = (surplus[i][0], surplus[i][1] - 1)
    while shortfall > 0:
        progressed = False
        for j, (a3, surp) in enumerate(surplus):
            if shortfall == 0:
                break
            if surp > 0:
                claimed[a3] += 1
                surplus[j] = (a3, surp - 1)
                shortfall -= 1
                progressed = True
        if not progressed:
            break
    print(f"  基础 {base}/学科;重分后 claimed {sum(claimed.values())}(目标 {args.target}, shortfall 残 {shortfall})")

    # 4. 逐 A3:按 normal cat 网格填,缺额放松到任意 cat(中段优先)
    per_subj_stat = []
    selected = []
    leftover = {a3: [] for a3 in A3_ORDER_EN}
    for a3 in A3_ORDER_EN:
        need = claimed.get(a3, 0)
        bkt = buckets[a3]
        flat = {cat: list(pile) for cat, pile in bkt.items()}
        taken = []
        # Pass A: 精确 cat 网格
        grid = _cat_targets(need)
        for cat, tgt in grid.items():
            pile = flat.get(cat, [])
            take = min(tgt, len(pile))
            taken.extend(pile[:take])
            flat[cat] = pile[take:]
        # Pass B: 放松 cat(任意桶,中段 normal 权重优先)补到 need
        if len(taken) < need:
            deficit = need - len(taken)
            for cat in sorted(range(10), key=lambda c: -NORMAL_W[c]):
                pile = flat.get(cat, [])
                if not pile or deficit <= 0:
                    continue
                take = min(deficit, len(pile))
                taken.extend(pile[:take])
                flat[cat] = pile[take:]
                deficit -= take
                if deficit <= 0:
                    break
        for cat, pile in flat.items():
            leftover[a3].extend(pile)
        taken = taken[:need]
        buckets[a3] = None
        per_subj_stat.append((a3, len(taken), need, orig_total[a3]))
        selected.extend(taken)

    # 5. 二轮补足:< target 从盈余 leftover 续取
    gap = args.target - len(selected)
    if gap > 0:
        order = sorted(A3_ORDER_EN, key=lambda a: len(leftover[a]), reverse=True)
        for a3 in order:
            if gap <= 0:
                break
            add = leftover[a3][:gap]
            selected.extend(add)
            gap -= len(add)

    random.shuffle(selected)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写入 {args.output}({len(selected)} 粒;门控检查 {gate_checked} 弃 {gate_rejected})")

    # 报告
    _a1 = collections.Counter(r.get("tag_A1") for r in selected)
    _a3 = collections.Counter(r.get("tag_A3") for r in selected)
    _cat = collections.Counter(r.get("h_score_cat") for r in selected)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    md = os.path.join("logs", f"seed_en_{ts}.md")
    os.makedirs("logs", exist_ok=True)
    L = [
        "# 英文学科均衡种子报告(min_overlap=%d)\n" % args.min_overlap,
        f"| 日期 | {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} |",
        "|---|---|",
        f"| 输入 | `{args.input}`({n} 篇) |",
        f"| 命中学科 | {total_matched}({total_matched/n*100:.1f}%) / {n_subj} |",
        f"| 目标/实选 | {args.target} / **{len(selected)}** |",
        f"| 门控检查/弃 | {gate_checked} / {gate_rejected} |",
        "",
        "## h_score_cat 分布(实际 vs normal)",
        "| cat | 实选 | normal% | 实际% |", "|---|---|---|---|",
    ]
    for c in range(10):
        L.append(f"| {c} | {_cat.get(c,0)} | {NORMAL_W[c]*100:.1f}% | {_cat.get(c,0)/max(1,len(selected))*100:.1f}% |")
    L += ["", "## A1 大域分布", "| A1 | 实选 |", "|---|---|"]
    for k in sorted(_a1.keys(), key=lambda x: (_a1[x], x), reverse=True):
        L.append(f"| {k} | {_a1[k]} |")
    L += ["", "## A3 学科详表(实选/配额/池)", "| A3 | 实选 | 配额 | 池 |", "|---|---|---|---|"]
    for a3, got, need, pool in per_subj_stat:
        flag = " ⚠️不足" if got < need else ""
        L.append(f"| {a3} | {got} | {need} | {pool} {flag}|")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"报告: {md}")
    print(f"  h_score_cat: " + " ".join(f"{c}:{_cat.get(c,0)}" for c in range(10)))


if __name__ == "__main__":
    main()