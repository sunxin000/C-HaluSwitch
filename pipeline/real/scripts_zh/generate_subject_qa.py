#!/usr/bin/env python3
"""
学科主题三维均衡生题驱动(中文短问答 PreciseWikiQA_ZH)

在既有 h_score_cat × region 两维之上,新增「学科主题 tag_A3」第三维均衡:从
data/zh_wiki/seeds_50000.jsonl(63 学科等配额、已过 reference 门控、未做敏感过滤)
按学科为主干等配额生题,学科内按 region≈0.6/0.2/0.2 + h_score_cat round-robin 尽力
分散,达到三维边际均衡。1000 题物理无法全交叉(1890 格),故学科等额为主、余两维边际尽力。

复用 utils.generate_question_zh.WikiQAZH.per_bin_generation_run_batch 的全套门控
(clean+简体时序+gold-guard+lint+sensitive+QDeduper+is_infobox_residue/melt+最短门槛),
run 级共享去重器跨 63 学科防同题。产 precise_qa_zh.subject1000.jsonl(带 tag_A1/A2/A3)。

用法:
  python scripts_zh/generate_subject_qa.py --target 1000
  python scripts_zh/generate_subject_qa.py --target 1000 \
       --seeds data/zh_wiki/seeds_50000.jsonl \
       --output data/zh_wiki/precise_qa_zh.subject1000.jsonl
"""

import os
import sys
import json
import csv
import math as _math
import random
import argparse
import collections
import datetime as _dt

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from utils.generate_question_zh import WikiQAZH, difficulty_of  # noqa: E402
from utils.query_gates import QDeduper  # noqa: E402

REGION_TARGET = {"domestic": 0.6, "regionless": 0.2, "foreign": 0.2}
SEED = 42
MAX_Q_LEN = 100  # 学科契合生题放宽题长上限(原 60)

# h_score_cat normal 权重(σ=2.0, 中心 4.5),归一化 —— 让子池 h_score 边际近 normal
_NW = [_math.exp(-((c - 4.5) ** 2) / (2 * 2.0 * 2.0)) for c in range(10)]
NORMAL_W = [x / sum(_NW) for x in _NW]


def _reservoir_normal(pool, target_size):
    """对池按 h_score_cat normal 权重做近似抽样,返回 target_size 条(中段 cat 多、两端少)。
    逐条以 w[cat] 的概率接受(带配额上限避免极端),不足再从剩余补足。"""
    by_cat = collections.defaultdict(list)
    for r in pool:
        by_cat[r.get("h_score_cat", -1)].append(r)
    for c in by_cat:
        random.shuffle(by_cat[c])
    # 各 cat 目标条数 = round(target_size * NORMAL_W[c])
    want = {c: int(round(target_size * NORMAL_W[c])) for c in range(10)}
    want[5] += target_size - sum(want.values())  # 补四舍五入到 target_size
    sub = []
    consumed = {}
    for c in range(10):
        take = min(want.get(c, 0), len(by_cat.get(c, [])))
        sub.extend(by_cat[c][:take])
        consumed[c] = take
    # 不足从各 cat 剩余随机补
    deficit = target_size - len(sub)
    if deficit > 0:
        rest = []
        for c in range(10):
            rest.extend(by_cat.get(c, [])[consumed.get(c, 0):])
        random.shuffle(rest)
        sub.extend(rest[:deficit])
    return sub


def build_subpool(pool, need, overshoot=3.0, region_target=REGION_TARGET):
    """从单学科池构造「region≈比例 + h_score_cat normal 分散」的子池。

    need: 该学科目标出题数;子池大小 ≈ need×overshoot(够 per_bin 重试补抽)。
    region 不足时从其它 region 填补,保证总数;h_score_cat 在子池内按 normal 权重抽样。
    稀有学科(池 < 子池目标)取全池。
    """
    target_size = int(need * overshoot) + 8
    if len(pool) <= target_size:
        return list(pool)
    by_reg = collections.defaultdict(list)
    for r in pool:
        by_reg[r.get("region", "unknown")].append(r)
    for reg in by_reg:
        random.shuffle(by_reg[reg])
    # 各 region 期望条数
    want = {reg: int(target_size * p) for reg, p in region_target.items()}
    want["domestic"] += target_size - sum(want.values())  # 补四舍五入
    sub = []
    # 先按 want 取,不足从最大池补
    deficit = 0
    for reg in ("domestic", "regionless", "foreign"):
        have = by_reg.get(reg, [])
        take = min(want.get(reg, 0), len(have))
        sub.extend(have[:take])
        deficit += want.get(reg, 0) - take
    if deficit > 0:
        # 从剩余最大的池补
        remaining = []
        for reg in ("domestic", "regionless", "foreign"):
            remaining.extend(by_reg.get(reg, [])[min(want.get(reg, 0), len(by_reg.get(reg, []))):])
        random.shuffle(remaining)
        sub.extend(remaining[:deficit])
    # h_score_cat:对组装好的子池按 normal 权重重抽样(target_size 条,中段多两端少)
    if len(sub) > target_size:
        sub = _reservoir_normal(sub, target_size)
    else:
        random.shuffle(sub)  # per_bin 内部也会 shuffle,这里再散一次
    return sub[:target_size] if len(sub) > target_size else sub


def _cat_targets(quota):
    """给定学科配额 quota,返回 {cat: 目标条数} normal 分配,总和=quota。"""
    tgt = {c: int(round(quota * NORMAL_W[c])) for c in range(10)}
    diff = quota - sum(tgt.values())
    tgt[5] = max(0, tgt.get(5, 0) + diff)  # 四舍五入差额并入中段
    return tgt


def downsample_normal(rows, target_total):
    """对已生成的题(rows: 含 tag_A3/h_score_cat/region)做「学科等配额 + 每学科 exact-normal cat」
    降采样到 target_total。每学科内按 cat 目标数取足;某 cat 不足则按 normal 权重顺序从其它 cat
    的剩余补足(graceful),从而在「生题成题率随 cat 偏热」的现实下强制输出 cat 边际近 normal。
    返回 (selected_rows, per_subj_cat_stat)。"""
    by_subj = collections.defaultdict(list)
    for r in rows:
        a3 = r.get("tag_A3") or r.get("_A3")
        if a3:
            by_subj[a3].append(r)
    subjects = sorted(by_subj.keys())
    n = len(subjects)
    base = target_total // n
    rem = target_total - base * n
    quota = {s: base + (1 if i < rem else 0) for i, s in enumerate(subjects)}
    selected = []
    stat = {}
    for s in subjects:
        by_cat = collections.defaultdict(list)
        for r in by_subj[s]:
            by_cat[r.get("h_score_cat", -1)].append(r)
        for c in by_cat:
            random.shuffle(by_cat[c])
        tgt = _cat_targets(quota[s])
        kept = []
        # Pass A: 精确 cat 目标(random within cat → 期望维持 region 6:2:2)
        for c in range(10):
            pile = by_cat.get(c, [])
            take = min(tgt.get(c, 0), len(pile))
            kept.extend(pile[:take])
            by_cat[c] = pile[take:]
        # Pass B: 不足 quota → 剩余按 normal 权重顺序补(中段优先,避免再偏热)
        if len(kept) < quota[s]:
            remain = []
            for c in sorted(range(10), key=lambda cc: -NORMAL_W[cc]):
                remain.extend(by_cat.get(c, []))
            kept.extend(remain[: quota[s] - len(kept)])
        kept = kept[: quota[s]]
        selected.extend(kept)
        cs = collections.Counter(r.get("h_score_cat") for r in kept)
        stat[s] = (len(kept), quota[s], cs)
    return selected, stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="data/zh_wiki/seeds_100000.jsonl")
    ap.add_argument("--output", default="data/zh_wiki/precise_qa_zh.subject2200.jsonl")
    ap.add_argument("--target", type=int, default=2200)
    ap.add_argument("--q_generator", default=None)
    ap.add_argument("--max_q_len", type=int, default=MAX_Q_LEN)
    ap.add_argument("--no_csv", action="store_true", help="不生成 CSV sidecar")
    ap.add_argument("--from_scratch", action="store_true", default=True)
    ap.add_argument("--enforce_normal", action="store_true",
                    help="过生成+每学科 exact-normal cat 降采样,强制输出 cat 边际近 normal(修生题偏热)")
    ap.add_argument("--overshoot", type=float, default=1.0,
                    help="enforce_normal 时每学科过生成倍数(默认 2.0),为降采样提供中/冷档富裕")
    args = ap.parse_args()

    random.seed(SEED)
    print(f"读种子 {args.seeds}")
    rows = [json.loads(l) for l in open(args.seeds, encoding="utf-8") if l.strip()]
    by_subj = collections.defaultdict(list)
    for r in rows:
        a3 = r.get("tag_A3") or r.get("_A3")
        if a3:
            by_subj[a3].append(r)
    subjects = sorted(by_subj.keys())
    n_subj = len(subjects)
    if n_subj == 0:
        raise RuntimeError("种子无 tag_A3,确认输入是 seeds_50000.jsonl")
    print(f"  {len(rows)} 粒 → {n_subj} 个学科桶")

    # 每学科配额:base=target//n,remainder 补到前几个
    base = args.target // n_subj
    remainder = args.target - base * n_subj
    quota = {s: base + (1 if i < remainder else 0) for i, s in enumerate(subjects)}
    print(f"  base={base}/学科, remainder={remainder}, 配额总和={sum(quota.values())}(目标 {args.target})")

    if args.from_scratch and os.path.exists(args.output):
        os.remove(args.output)

    qa = WikiQAZH(q_generator=args.q_generator, max_q_len=args.max_q_len)
    deduper = QDeduper(threshold=0.9)   # run 级跨学科去重
    print(f"L0/L1 门控启用(复用 per_bin):clean+简体+gold-guard+lint+sensitive+去重+infobox拒绝+最短门槛+ref 2×加长+学科契合prompt+题长≤{args.max_q_len}")

    total = 0
    per_subj_kept = collections.OrderedDict()
    for s in subjects:
        pool = by_subj[s]
        # enforce_normal: 过生成(overshoot×)为后续 exact-normal 降采样提供中/冷档富裕
        need_gen = int(quota[s] * args.overshoot) if args.enforce_normal else quota[s]
        subpool = build_subpool(pool, need=need_gen)
        kept = qa.per_bin_generation_batch(
            subpool, args.output, need=need_gen,
            deduper=deduper, quality_gates_enabled=True)
        per_subj_kept[s] = kept
        total += kept
        show_need = need_gen if args.enforce_normal else quota[s]
        print(f"  学科 {s}: 池{len(pool)}→子池{len(subpool)} → 出题 {kept}/{show_need} | 累计 {total}/{args.target}")

    # ── enforce_normal Phase 2: 每学科 exact-normal cat 降采样到 target ──
    if args.enforce_normal:
        raw = [json.loads(l) for l in open(args.output, encoding="utf-8") if l.strip()] \
            if os.path.exists(args.output) else []
        print(f"\n[enforce_normal] 过生成 raw={len(raw)} → 降采样到 {args.target}(每学科 exact-normal cat)")
        selected, dn_stat = downsample_normal(raw, args.target)
        random.shuffle(selected)
        with open(args.output, "w", encoding="utf-8") as f:
            for r in selected:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[enforce_normal] 写入 {len(selected)} 题(normal cat 强制)")
        for s in sorted(dn_stat):
            kept, q, cs = dn_stat[s]
            flag = "" if kept >= q else " ⚠️不足"
            print(f"   {s}: {kept}/{q}{flag}  cat分布={dict(sorted(cs.items()))}")

    # 三维边际分布报告
    out = [json.loads(l) for l in open(args.output, encoding="utf-8") if l.strip()] if os.path.exists(args.output) else []
    cat_dist = collections.Counter(r.get("h_score_cat") for r in out)
    reg_dist = collections.Counter(r.get("region") for r in out)
    a1_dist = collections.Counter(r.get("tag_A1") for r in out)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    md = os.path.join("logs", f"seed_subject_qa_{ts}.md")
    os.makedirs("logs", exist_ok=True)
    L = [
        "# 学科三维均衡生题报告(中文短问答)\n",
        f"| 生题日期 | {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} |",
        f"|---|---|",
        f"| 种子 | `{args.seeds}`({len(rows)} 粒,{n_subj} 学科) |",
        f"| 目标/实出 | {args.target} / **{len(out)}** |",
        f"| 配额 | base {base}/学科 + remainder {remainder} |",
        f"| 题长上限 | {args.max_q_len} |",
        "",
        "## 三维边际分布(实出)",
        "**h_score_cat(10 档,目标 normal σ=2.0)**:",
        "| cat | 实出 | normal目标% | 实际% |",
        "|---|---|---|---|",
    ]
    for c in range(10):
        L.append(f"| {c} | {cat_dist.get(c, 0)} | {NORMAL_W[c]*100:.1f}% | {cat_dist.get(c,0)/max(1,len(out))*100:.1f}% |")
    L += [
        "",
        f"**region(3 档,目标 6:2:2)**: {dict(reg_dist)}",
        f"**A1 大域**: {dict(sorted(a1_dist.items()))}",
        "",
        "## 每学科出题(实出/配额)",
        "| tag_A3 | 实出 | 配额 | 池大小 |",
        "|---|---|---|---|",
    ]
    for s in subjects:
        flag = "" if per_subj_kept[s] >= quota[s] else " ⚠️不足"
        L.append(f"| {s} | {per_subj_kept[s]} | {quota[s]} | {len(by_subj[s])} |{flag}")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"\n生题完成: {len(out)} 题 → {args.output}")
    print(f"  h_score_cat: {dict(sorted(cat_dist.items()))}")
    print(f"  region: {dict(reg_dist)}  | A1: {dict(sorted(a1_dist.items()))}")
    print(f"  报告: {md}")

    # CSV sidecar(Excel 友好,utf-8-sig;无 revid/title_long)
    if not args.no_csv and out:
        csv_path = args.output if args.output.lower().endswith(".jsonl") else args.output + ".jsonl"
        csv_path = (args.output.rsplit(".", 1)[0] if "." in os.path.basename(args.output) else args.output) + ".csv"
        cols = ["title", "difficulty", "region", "h_score_cat", "tag_A1", "tag_A2", "tag_A3",
                "prompt", "answer", "categories", "reference", "knowledge_source", "pageid", "qtype"]
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in out:
                rr = dict(r)
                rr["categories"] = "; ".join(rr.get("categories", []) or [])
                w.writerow(rr)
        print(f"  CSV: {csv_path}({len(out)} 行)")

    # v1 extinfo CSV(对外交付格式:num/prompt/label/extinfo,类别两级 L1=tag_A2/L2=tag_A3)
    if not args.no_csv and out:
        from utils.bench_extinfo_csv import write_v1_with_easyread
        stem = (args.output.rsplit(".", 1)[0] if "." in os.path.basename(args.output) else args.output)
        v1_csv_path = stem + ".v1.csv"
        _, easy_csv = write_v1_with_easyread(out, v1_csv_path)
        print(f"  v1 CSV: {v1_csv_path}({len(out)} 行)")
        print(f"  easyread CSV: {easy_csv}({len(out)} 行)")


if __name__ == "__main__":
    main()