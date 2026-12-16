#!/usr/bin/env python3
"""
10w/20w 学科均衡种子(中文短问答 PreciseWikiQA_ZH)

在 select_seeds_subject.py(63 学科等配额)之上,叠加三维形状与新门控:

  ① 学科主题(tag_A3)类别均衡覆盖 —— 每 A3 等配额(target//63),不足取全部、
     缺额按盈余学科重分 + 二轮补足(沿用既有逻辑)。
  ② h_score_cat 呈 normal 分布 —— 每 A3 内按 normal 权重 nw[cat] 分配各 cat 配额
     (σ=2.0, 中段 cat 多、两端少)。
  ③ region 国内/国外/无域性 ≈ 6:2:2 —— 每 (A3, cat) 内按 region_ratios 分配。
  ④ **reference 段落级抽取(2026-08-06 重做)**:输入改用简体源(.sc.jsonl,由
     scripts_zh/simplify_wiki_source.py 一次性 t2s)。utils.ref_extract.extract_reference()
     clean_wikitext 整篇→按自然段切块→剔列表/infobox/表格残片/乱码/非prose 段→
     保留完整段[120,800](不掐头去尾,超长仅句末截断绝不句中断)→指代残缺段带前段首句
     补主语→按学科关键词 overlap(≥min_overlap)+ 事实密度 + 长度居中选最佳,预存到
     种子行 `reference` 字段供下游生题直接用。零 LLM 成本。

输入: data/zh_wiki/doc_zhwiki_official_h_score.sc.jsonl(简体源,355571 篇)
输出: data/zh_wiki/seeds_{100000,200000}.jsonl(原行全字段 + tag_A1/A2/A3 + 预存 reference)
      + logs/seed_100k_<TS>.md(A1/A3 分布 + h_score_cat 实际 vs normal + region vs 6:2:2
        + 门控弃量 + 每学科实选/配额/池)

复用: scripts_zh.select_seeds_subject(SUBJECT_MAP/classify_subject/A3_ORDER)、
      utils.ref_extract.extract_reference(清洗链在 ref_extract 内部用 ref_cleaner)。

用法:
  python scripts_zh/select_seeds_100k.py --target 200000 --min_overlap 1 \
      --output data/zh_wiki/seeds_200000.jsonl
  python scripts_zh/select_seeds_100k.py --no_discipline_gate   # 兜底:关学科门控
"""

import os
import sys
import re
import json
import math
import random
import argparse
import collections
import datetime as _dt

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from scripts_zh.select_seeds_subject import SUBJECT_MAP, classify_subject, A3_ORDER  # noqa: E402
from utils.ref_extract import extract_reference  # noqa: E402
try:
    from utils.opencc_util import to_simplified as _to_simplified
except ImportError:
    _to_simplified = lambda x: x  # noqa: E731

SEED = 42
REGION_RATIOS = {"domestic": 0.6, "regionless": 0.2, "foreign": 0.2}
REGIONS = ("domestic", "regionless", "foreign")


# ---------------------------------------------------------------------------
# 学科关键词集(用于 reference 学科契合门控):SUBJECT_MAP 关键词 ∪ {A1/A2/A3 名称}
# 简体化后子串匹配。比单纯 categories 关键词更宽,提升 body 命中率。
# ---------------------------------------------------------------------------
A3_KEYWORDS = {}   # a3 -> set[simplified keyword]
A3_NAMES = {}      # a3 -> (a1, a2, a3) 简体名
for _a1, _a2, _a3, _kws in SUBJECT_MAP:
    _ks = set(_to_simplified(k) for k in _kws)
    for _name in (_a1, _a2, _a3):
        _name_s = _to_simplified(_name)
        # 名称切词:整体 + 去掉常见连接词后的子串(粗切)
        _ks.add(_name_s)
        for _tok in re.split(r"[·・与和]", _name_s):
            _tok = _tok.strip()
            if len(_tok) >= 2:
                _ks.add(_tok)
    A3_KEYWORDS[_a3] = _ks
    A3_NAMES[_a3] = (_to_simplified(_a1), _to_simplified(_a2), _to_simplified(_a3))


# ---------------------------------------------------------------------------
# normal 权重(h_score_cat 0-9, σ=2.0, 中心 4.5),归一化
# ---------------------------------------------------------------------------
def _normal_weights(sigma=2.0):
    xs = [math.exp(-((c - 4.5) ** 2) / (2 * sigma * sigma)) for c in range(10)]
    s = sum(xs)
    return [x / s for x in xs]


NORMAL_W = _normal_weights(2.0)


def _grid_targets(q_a3):
    """给定 A3 配额 q_a3,返回 (cat, region) -> 目标条数 字典(normal × 6:2:2)。"""
    grid = {}
    raw = {}
    for cat in range(10):
        for reg in REGIONS:
            raw[(cat, reg)] = q_a3 * NORMAL_W[cat] * REGION_RATIOS[reg]
    # 四舍五入 + 修正到 q_a3
    tot = 0
    for k in raw:
        grid[k] = int(round(raw[k]))
        tot += grid[k]
    # 差额并入 (cat=4 or 5, domestic) 中段格,微调到 q_a3
    diff = q_a3 - tot
    anchor = (5, "domestic")
    grid[anchor] = max(0, grid.get(anchor, 0) + diff)
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/zh_wiki/doc_zhwiki_official_h_score.sc.jsonl",
                    help="简体源(由 simplify_wiki_source.py 产);回退可指繁体原源")
    ap.add_argument("--output", default="data/zh_wiki/seeds_100000.jsonl")
    ap.add_argument("--target", type=int, default=100000)
    ap.add_argument("--min_ref_chars", type=int, default=120,
                    help="reference 最短字符(2026-08-06 新门控:段落级,120~800)")
    ap.add_argument("--max_ref_chars", type=int, default=800,
                    help="reference 最长字符;超长仅在句末截断,不句中断")
    ap.add_argument("--min_overlap", type=int, default=1,
                    help="学科 reference 门控:候选段至少命中 min_overlap 个 A3 关键词")
    ap.add_argument("--no_discipline_gate", action="store_true",
                    help="关闭学科 reference 门控(仅做通用 reference 抽取,兜底用)")
    args = ap.parse_args()

    random.seed(SEED)
    discipline_gate = not args.no_discipline_gate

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
            a1, a2, a3 = classify_subject(r.get("categories", []))
            if a3 is None:
                unmatched += 1
                continue
            r["_A1"], r["_A2"], r["_A3"] = a1, a2, a3
            pools[a3].append(r)
    n_subj = len(pools)
    total_matched = sum(len(v) for v in pools.values())
    print(f"  读 {n} 篇 → 命中学科 {total_matched}({total_matched/n*100:.1f}%) 分布于 {n_subj}/63 学科;未命中 {unmatched}")

    for a3 in pools:
        random.shuffle(pools[a3])

    # 2. 预门控:把每篇命中文档过学科/通用 reference 抽取一次,通过者按 (cat,region) 入桶(存 reference)。
    #    段落级抽取:clean_wikitext 整篇→自然段切块→剔列表/infobox/乱码/非prose 段→
    #    [120,800] 完整段(超长仅句末截断)→指代段带前段首句→按 (overlap,事实密度,长度居中) 选最佳。
    def _gate(doc):
        a3 = doc.get("_A3")
        kws = A3_KEYWORDS.get(a3) if (discipline_gate and a3) else None
        return extract_reference(
            doc.get("document", ""), a3_kws=kws,
            min_chars=args.min_ref_chars, max_chars=args.max_ref_chars,
            min_overlap=args.min_overlap, carry_first_sentence=True)

    print(f"  预门控({'学科契合' if discipline_gate else '通用'} min_overlap={args.min_overlap})...")
    gate_checked = gate_rejected = 0
    buckets = {a3: collections.defaultdict(list) for a3 in A3_ORDER}  # a3 -> (cat,region) -> [rr]
    gated_total = {a3: 0 for a3 in A3_ORDER}
    orig_total = {a3: 0 for a3 in A3_ORDER}
    for a3 in A3_ORDER:
        for r in pools.get(a3, []):
            orig_total[a3] += 1
            gate_checked += 1
            ok, ref = _gate(r)
            if not ok:
                gate_rejected += 1
                continue
            rr = {k: v for k, v in r.items() if not k.startswith("_")}
            rr["tag_A1"] = r.get("_A1"); rr["tag_A2"] = r.get("_A2"); rr["tag_A3"] = r.get("_A3")
            rr["reference"] = ref
            cat = r.get("h_score_cat")
            reg = r.get("region")
            if reg not in REGIONS:
                reg = "domestic"
            buckets[a3][(cat, reg)].append(rr)
            gated_total[a3] += 1
    print(f"  门控检查 {gate_checked} 弃 {gate_rejected} → 可用 {sum(gated_total.values())}")

    # 3. 学科等配额(A3 均衡):基于「门控后」gated_total 重分到 100000(盈余学科吸收 shortfall)
    n_subjects = len(A3_ORDER)
    base = args.target // n_subjects
    remainder = args.target - base * n_subjects
    quota = {a3: base for a3 in A3_ORDER}
    claimed = {a3: min(quota[a3], gated_total[a3]) for a3 in A3_ORDER}
    shortfall = sum(quota[a3] - claimed[a3] for a3 in A3_ORDER)
    surplus = [(a3, gated_total[a3] - quota[a3]) for a3 in A3_ORDER if gated_total[a3] > quota[a3]]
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
    print(f"  基础配额 {base}/学科;remainder {remainder};重分后 claimed 总和 {sum(claimed.values())}(目标 {args.target}, shortfall 残 {shortfall})")

    # 4. 逐 A3:从 (cat,region) 桶按 normal×6:2:2 网格填充,缺额先放松 region(同 cat)再放松 cat(任意桶)
    per_subj_stat = []
    selected = []
    leftover = {a3: [] for a3 in A3_ORDER}   # 各 A3 填完后桶里剩余(供二轮补足)
    for a3 in A3_ORDER:
        need = claimed.get(a3, 0)
        bkt = buckets[a3]
        # 展平桶内顺序(已 shuffle 过);为放松 cat 时按 normal 权重优先取中段
        flat = {k: list(v) for k, v in bkt.items()}
        taken = []
        # Pass A: 精确 (cat,region) 网格
        grid = _grid_targets(need)
        for (cat, reg), tgt in grid.items():
            pile = flat.get((cat, reg), [])
            take = min(tgt, len(pile))
            taken.extend(pile[:take])
            flat[(cat, reg)] = pile[take:]
        # Pass B: 放松 region —— 同 cat 任意 region 补
        cat_deficit = {}
        for cat in range(10):
            want_cat = sum(_grid_targets(need).get((cat, r), 0) for r in REGIONS)
            got_cat = sum(1 for t in taken if t.get("h_score_cat") == cat)
            cat_deficit[cat] = max(0, want_cat - got_cat)
        for cat in range(10):
            if cat_deficit.get(cat, 0) <= 0:
                continue
            for reg in REGIONS:
                pile = flat.get((cat, reg), [])
                if pile and cat_deficit[cat] > 0:
                    take = min(cat_deficit[cat], len(pile))
                    taken.extend(pile[:take])
                    flat[(cat, reg)] = pile[take:]
                    cat_deficit[cat] -= take
        # Pass C: 放松 cat —— 任意桶按 normal 权重顺序补到 need(取后须从 flat 扣减,
        # 否则 leftover 会含已取条目 → 二轮补足重复选种。2026-08-06 修)
        if len(taken) < need:
            deficit = need - len(taken)
            for cat in sorted(range(10), key=lambda c: -NORMAL_W[c]):  # 中段优先
                for reg in REGIONS:
                    pile = flat.get((cat, reg), [])
                    if not pile or deficit <= 0:
                        continue
                    take = min(deficit, len(pile))
                    taken.extend(pile[:take])
                    flat[(cat, reg)] = pile[take:]
                    deficit -= take
                if deficit <= 0:
                    break
        # 桶内剩余留存(供二轮补足)—— 此时 flat 仅含真正未取条目
        leftover[a3] = []
        for (cat, reg), pile in flat.items():
            leftover[a3].extend(pile)
        # 截断到 need(防御性)
        taken = taken[:need]
        buckets[a3] = None  # 释放内存
        per_subj_stat.append((a3, len(taken), need, orig_total[a3]))
        selected.extend(taken)

    # 5. 二轮补足:总数 < target → 从盈余学科 leftover(已门控、未用)续取
    gap = args.target - len(selected)
    if gap > 0:
        order = sorted(A3_ORDER, key=lambda a: len(leftover[a]), reverse=True)
        for a3 in order:
            if gap <= 0:
                break
            add = leftover[a3][:gap]
            selected.extend(add)
            leftover[a3] = leftover[a3][len(add):]
            gap -= len(add)
        per_subj_stat = [(a3, got, need, ot)
                         for (a3, got, need, ot) in sorted(per_subj_stat, key=lambda x: x[0])]
        # 重算 kept_by 用于报告
        kept_counter = collections.Counter(r.get("tag_A3") for r in selected)
        per_subj_stat = [(a3, kept_counter.get(a3, 0), claimed.get(a3, 0), orig_total[a3]) for a3 in A3_ORDER]

    random.shuffle(selected)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写入 {args.output}({len(selected)} 粒;门控检查 {gate_checked} 弃 {gate_rejected})")

    # 5. 报告
    _a1 = collections.Counter(r.get("tag_A1") for r in selected)
    _a3 = collections.Counter(r.get("tag_A3") for r in selected)
    _cat = collections.Counter(r.get("h_score_cat") for r in selected)
    _reg = collections.Counter(r.get("region") for r in selected)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    md = os.path.join("logs", f"seed_100k_{ts}.md")
    os.makedirs("logs", exist_ok=True)
    L = [
        f"# 10w 学科均衡种子报告(学科门控={discipline_gate}, min_overlap={args.min_overlap})\n",
        f"| 生成日期 | {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} |",
        f"|---|---|",
        f"| 输入 | `{args.input}`({n} 篇) |",
        f"| 命中学科 | {total_matched}({total_matched/n*100:.1f}%) / {n_subj} 学科 |",
        f"| 目标 | {args.target} |",
        f"| 实选 | **{len(selected)}** |",
        f"| 门控检查 / 弃 | {gate_checked} / {gate_rejected} |",
        "",
        "## h_score_cat 分布(实际 vs normal 目标)",
        "| cat | 实选 | normal目标% | 实际% |",
        "|---|---|---|---|",
    ]
    for c in range(10):
        L.append(f"| {c} | {_cat.get(c,0)} | {NORMAL_W[c]*100:.1f}% | {_cat.get(c,0)/max(1,len(selected))*100:.1f}% |")
    L += ["", "## region 分布(目标 6:2:2)", "| region | 实选 | % |", "|---|---|---|"]
    for rg in REGIONS + ("unknown",):
        if _reg.get(rg, 0):
            L.append(f"| {rg} | {_reg.get(rg,0)} | {_reg.get(rg,0)/max(1,len(selected))*100:.1f}% |")
    L += ["", "## A1 大域分布", "| A1 | 实选 |", "|---|---|"]
    for k in sorted(_a1.keys(), key=lambda x: (_a1[x], x), reverse=True):
        L.append(f"| {k} | {_a1[k]} |")
    L += ["", "## A3 学科详表(实选/配额/池)", "| A3 | 实选 | 配额 | 池大小 |", "|---|---|---|---|"]
    for a3, got, need, pool in per_subj_stat:
        flag = " ⚠️不足" if got < need else ""
        L.append(f"| {a3} | {got} | {need} | {pool} {flag}|")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"报告: {md}")
    print(f"  h_score_cat: " + " ".join(f"{c}:{_cat.get(c,0)}" for c in range(10)))
    print(f"  region: " + " ".join(f"{rg}:{_reg.get(rg,0)}" for rg in REGIONS))


if __name__ == "__main__":
    main()