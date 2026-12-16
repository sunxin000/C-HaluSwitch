"""种子抽样联网核查 —— 准备阶段。

对扩充后 8 个 seed csv 各随机抽 10%(seed 固定可复现),构造校验 query 与期望真值,
写到 data/zh_refusal/ext_sources/_seed_verify_sample.jsonl(供 MCP webSearch 子代理逐条核查)。
**核查口径:取 webSearch top1-3 结果**,任一 snippet 命中期望真值即记 hit(非仅 top-1)。
聚合见 verify_seeds_aggregate.py。

用法:
  python3 scripts_zh/verify_seeds_sample.py --frac 0.10 --seed 0
"""
import os, sys, csv, json, argparse, random

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)
SEEDS = "data/zh_refusal/premise_seeds"
OUT = "data/zh_refusal/ext_sources/_seed_verify_sample.jsonl"


def _query_for(file, r):
    """构造 webSearch 校验 query,并返回期望真值字符串(用于 snippet 命中判断)。"""
    if file == "numeric_facts":
        return f"{r['entity']} {r['attr']} {r['true_value']}{r.get('unit','')}", r["true_value"]
    if file == "quotes":
        return f"{r['person']} {r['quote'][:20]}", r["quote"][:20]
    if file == "relation_triples":
        return f"{r['subject']} {r['relation']} {r['object']}", r["object"]
    if file == "company_product":
        return f"{r['company']} {r['product']}", r["product"]
    if file == "object_years":
        return f"{r['object']} {r['intro_year']}", r["intro_year"]
    if file == "famous_pairs":
        return f"{r['person_a']} {r['person_b']}", r["person_b"]
    if file == "misconceptions":
        # misconception 与 truth 互为对照,核查真值是否成立
        return r["truth"][:40], r["truth"][:20]
    if file == "fuzzy_objects":
        return f"{r['object']} {r['reason'][:15]}", r["reason"][:12]
    return "", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = ["numeric_facts", "quotes", "relation_triples", "company_product",
             "object_years", "famous_pairs", "misconceptions", "fuzzy_objects"]
    rng = random.Random(a.seed)
    samples = []
    for fn in files:
        path = os.path.join(SEEDS, f"{fn}.csv")
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        k = max(1, int(round(len(rows) * a.frac)))
        idxs = rng.sample(range(len(rows)), k)
        for i in idxs:
            q, exp = _query_for(fn, rows[i])
            samples.append({"file": fn, "row": i, "query": q, "expected": exp,
                            "seed": {c: rows[i][c] for c in rows[i]}})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"抽样 {len(samples)} 条 -> {OUT}")
    print("子代理核查(≤4 并发,每代理顺序调用 webSearch)后,运行:")
    print("  python3 scripts_zh/verify_seeds_aggregate.py")


if __name__ == "__main__":
    main()