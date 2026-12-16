"""种子抽样核查 —— 聚合阶段。

读 _seed_verify_sample.jsonl 与 _seed_verify_results_*.jsonl(子代理 webSearch 结果),
计算 snippet 中期望真值命中率,产 seed_verify_report.jsonl + 控制台不一致率。
**口径:取 top1-3** —— 优先读结果行的 `snippets` 列表(top1-3),任一命中期望真值即 hit;
无 `snippets` 则回落单 `snippet`+`title`。

结果文件每行:{file, row, query, expected, found, note}
"""
import os, sys, json, re, glob

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

SAMPLE = "data/zh_refusal/ext_sources/_seed_verify_sample.jsonl"
RES_GLOB = "data/zh_refusal/ext_sources/_seed_verify_results_*.jsonl"
REPORT = "data/zh_refusal/ext_sources/seed_verify_report.jsonl"


def _norm(s):
    return re.sub(r"[\s~\-—·、,，。.！!？?：:;；()（）\[\]【】《》「」\"'\"]+", "", (s or ""))


def main():
    samples = [json.loads(l) for l in open(SAMPLE, encoding="utf-8") if l.strip()]
    by_idx = {(s["file"], s["row"]): s for s in samples}
    results = {}
    for p in glob.glob(RES_GLOB):
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            try:
                o = json.loads(l)
            except Exception:
                continue
            results[(o.get("file"), o.get("row"))] = o

    n_hit = n_miss = n_nosrch = 0
    by_file = {}
    with open(REPORT, "w", encoding="utf-8") as f:
        for s in samples:
            r = results.get((s["file"], s["row"]))
            exp = _norm(s["expected"])
            if not r:
                note = "no_search_result"; found = None; n_nosrch += 1
            else:
                # top1-3:优先用 snippets 列表(top1-3),任一命中即 hit;否则回落单 snippet+title
                snips = r.get("snippets") or []
                if snips:
                    blob = " ".join(_norm((s.get("snippet") or "") + " " + (s.get("title") or "")) for s in snips)
                else:
                    blob = _norm((r.get("snippet") or "") + " " + (r.get("title") or ""))
                found = exp in blob
                note = "hit" if found else "mismatch"
                if found:
                    n_hit += 1
                else:
                    n_miss += 1
            by_file.setdefault(s["file"], [0, 0, 0])  # hit, miss, total
            by_file[s["file"]][2] += 1
            if found:
                by_file[s["file"]][0] += 1
            elif r:
                by_file[s["file"]][1] += 1
            f.write(json.dumps({"file": s["file"], "row": s["row"],
                                "query": s["query"], "expected": s["expected"],
                                "found": found, "note": note,
                                "snippet": (r or {}).get("snippet", "")[:200]},
                               ensure_ascii=False) + "\n")
    tot = n_hit + n_miss
    print(f"核查汇总:命中 {n_hit} / 不一致 {n_miss} / 未检索 {n_nosrch} / 总 {len(samples)}")
    if tot:
        print(f"  命中率(有检索结果中): {n_hit/tot:.1%}  不一致率: {n_miss/tot:.1%}")
    print("按文件(命中/不一致/总数):")
    for fn, (h, m, t) in by_file.items():
        print(f"  {fn}: {h}/{m}/{t}")
    print(f"报告 -> {REPORT}")


if __name__ == "__main__":
    main()