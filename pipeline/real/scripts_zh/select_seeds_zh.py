#!/usr/bin/env python3
"""
从 wiki 语料库分层抽样出知识种子(中文短问答 PreciseWikiQA_ZH)

输入: data/zh_wiki/doc_zhwiki_official_h_score.jsonl(355,571 行, 1 行=1 篇文章)
输出: data/zh_wiki/seeds_20000.jsonl(原行全字段子集, 20000 粒)
      + logs/seed_select_<TS>.md(每桶每 region 实选数摘要)

采样口径(对齐出题的 per_bin 分桶 + region_ratios):
  10 个 h_score_cat 桶 × region_ratios{domestic:0.6, regionless:0.2, foreign:0.2}
  总 20000 → 每桶 2000 → 1200 domestic / 400 regionless / 400 foreign
  (与出题 per_bin=200 每 120/40/40 同比例, 只是放大 10× 作种子池 superset;
   经第 2 步 Qwen 敏感过滤后仍远超每桶 200 的出题主目标。)

固定 seed=42 保证可复现。某 (cat, region) 池不足配额时取全部并记录"不足"。

用法:
  python scripts_zh/select_seeds_zh.py
  python scripts_zh/select_seeds_zh.py --target 20000 \
       --input data/zh_wiki/doc_zhwiki_official_h_score.jsonl \
       --output data/zh_wiki/seeds_20000.jsonl
"""

import os
import sys
import json
import random
import argparse
import collections
import datetime as _dt

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

DEFAULT_REGION_RATIOS = {"domestic": 0.6, "regionless": 0.2, "foreign": 0.2}
SEED = 42

# ---- reference 限制(种子阶段前置卡:文档能否产出干净 reference section)----
from utils.qa_utils import split_doc  # noqa: E402
from utils.ref_cleaner import clean_wikitext, is_infobox_residue, melt_infobox_fields  # noqa: E402
try:
    from utils.opencc_util import to_simplified as _to_simplified
except ImportError:
    _to_simplified = lambda x: x  # noqa: E731


class _CharTok:
    """字符级 tokenizer(无 transformers 时 split_doc 退化,长度近似用字符数)。"""
    def encode(self, s):
        return list(s)


_ENC = _CharTok()


def seed_has_clean_section(document, min_chars=60, min_tok=160, max_tok=400):
    """种子文档能否产出至少一段干净 reference(对齐生题时的 section 级门控)。

    切 section → clean_wikitext → 简体 → is_infobox_residue(管道符可见时检测)→
    melt_infobox_fields → 长度 ≥ min_chars。任一 section 通过即 True(留种);
    全为 infobox/表格倾倒或过短(纯结构化 dump 文档)→ False(弃种)。
    与生题时 generate_question_zh.py 的 section 级拒绝互补:种子级剔无救文档,
    生题级剔单次随机抽到的坏 section。
    """
    if not document:
        return False
    try:
        sections = split_doc(document, "en", _ENC, keep_end=False, keep_colon=False,
                             MIN_LEN=min_tok, MAX_LEN=max_tok)
    except Exception:
        sections = [document]
    if len(sections) > 2:
        sections = sections[:-1]
    for sec in sections:
        c = _to_simplified(clean_wikitext(sec)).strip()
        if not c:
            continue
        if is_infobox_residue(c):          # 重结构化残片:此 section 不可用,试下一段
            continue
        m = melt_infobox_fields(c).strip()
        if len(m) >= min_chars:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/zh_wiki/doc_zhwiki_official_h_score.jsonl")
    ap.add_argument("--output", default="data/zh_wiki/seeds_20000.jsonl")
    ap.add_argument("--target", type=int, default=20000)
    ap.add_argument("--region_ratios", default=None,
                    help='JSON,默认 {"domestic":0.6,"regionless":0.2,"foreign":0.2}')
    ap.add_argument("--per_cat", type=int, default=None,
                    help="每桶目标条数;不传则 = target/桶数")
    ap.add_argument("--apply_ref_gate", dest="apply_ref_gate",
                    action="store_true", default=True,
                    help="种子阶段 reference 限制:文档产不出干净 section 即弃种(默认开)")
    ap.add_argument("--no_ref_gate", dest="apply_ref_gate", action="store_false")
    ap.add_argument("--min_ref_chars", type=int, default=60,
                    help="干净 section 最短字符门槛(对齐 config ref_min_chars)")
    ap.add_argument("--ref_min_tokens", type=int, default=160)
    ap.add_argument("--ref_max_tokens", type=int, default=400)
    args = ap.parse_args()

    ratios = json.loads(args.region_ratios) if args.region_ratios else DEFAULT_REGION_RATIOS
    random.seed(SEED)

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    bins2 = collections.defaultdict(list)
    for r in rows:
        bins2[(r.get("h_score_cat", 0), r.get("region", "unknown"))].append(r)
    cats = sorted({k for k, _ in bins2.keys()})
    n_cat = len(cats)
    per_cat = args.per_cat or (args.target // n_cat)

    # 每 (cat, region) 池先 shuffle
    for key in bins2:
        random.shuffle(bins2[key])

    selected = []
    stat = collections.OrderedDict()
    short_cells = []
    gate_rejected = 0
    gate_checked = 0
    for c in cats:
        shares = {k: max(int(per_cat * v), 0) for k, v in ratios.items()}
        shares["domestic"] += per_cat - sum(shares.values())  # 四舍五入补到 domestic
        row_cat = 0
        per_cell = collections.OrderedDict()
        for reg in ("domestic", "regionless", "foreign"):
            pool = bins2.get((c, reg), [])
            need = shares.get(reg, 0)
            pick = []
            if args.apply_ref_gate:
                # 按池顺序逐个过 reference 门控,凑够 need 为止(over-sample 自池)
                for r in pool:
                    gate_checked += 1
                    if seed_has_clean_section(r.get("document", ""),
                                              min_chars=args.min_ref_chars,
                                              min_tok=args.ref_min_tokens,
                                              max_tok=args.ref_max_tokens):
                        pick.append(r)
                        if len(pick) >= need:
                            break
                    else:
                        gate_rejected += 1
            else:
                pick = pool[:need]
            if len(pick) < need:
                short_cells.append((c, reg, len(pool), need))
            selected.extend(pick)
            per_cell[reg] = f"{len(pick)}/{need}(池{len(pool)})"
            row_cat += len(pick)
        stat[f"cat{c}"] = f"{row_cat} | " + " ".join(f"{k}:{v}" for k, v in per_cell.items())

    random.shuffle(selected)  # 全局打乱,避免同桶同 region 连片

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 分布校核
    reg_dist = collections.Counter(r.get("region") for r in selected)
    cat_dist = collections.Counter(r.get("h_score_cat") for r in selected)

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    md_path = os.path.join("logs", f"seed_select_{ts}.md")
    os.makedirs("logs", exist_ok=True)
    lines = [
        "# 知识种子抽样报告(中文短问答)\n",
        f"| 抽样日期 | {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} |",
        f"|---|---|",
        f"| 源语料 | `{args.input}`({len(rows)} 行) |",
        f"| 种子输出 | `{args.output}` |",
        f"| 目标/实选 | {args.target} / **{len(selected)}**(每桶目标 {per_cat},seed={SEED}) |",
        f"| reference 门控 | {'开启(ref_min_chars='+str(args.min_ref_chars)+')' if args.apply_ref_gate else '关闭'} |",
        f"| 门控检查/弃种 | 检查 {gate_checked} · 弃 {gate_rejected}(纯结构化 dump/过短文档) |",
        f"| region 比例 | 目标 {ratios} | 实测 {dict(reg_dist)} |",
        "",
        "## 每桶每 region 实选数(实选/目标(池大小))",
    ]
    for k, v in stat.items():
        lines.append(f"- {k}: {v}")
    if short_cells:
        lines.append("")
        lines.append("## ⚠️ 配额不足的桶(已取全部,出题时该子池偏少)")
        lines.append("| cat | region | 池大小 | 目标 |")
        lines.append("|---|---|---|---|")
        for c, reg, pool, need in short_cells:
            lines.append(f"| {c} | {reg} | {pool} | {need} |")
    lines += ["", f"## h_score_cat 分布(实选)", f"{dict(sorted(cat_dist.items()))}"]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"种子抽样:{len(rows)} → {len(selected)}(每桶 {per_cat})")
    print(f"  region: {dict(reg_dist)}")
    if args.apply_ref_gate:
        print(f"  reference 门控: 检查 {gate_checked} · 弃 {gate_rejected}(纯结构化 dump/过短文档)")
    print(f"  输出: {args.output}")
    print(f"  报告: {md_path}")
    if short_cells:
        print(f"  ⚠️ {len(short_cells)} 个 (cat,region) 池不足配额,已取全部")


if __name__ == "__main__":
    main()