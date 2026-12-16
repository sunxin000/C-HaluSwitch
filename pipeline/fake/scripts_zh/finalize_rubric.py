"""Rubric 生成(解析失败重试 5 次后弃题)+ 清洗题集 CSV + 回填 rubric 列 + 重键 rubrics 行序。

流程:
  1. 调 tasks_zh.rubric_judge_zh.do_rubric:对每题最多 6 次尝试(1+5 重试)生成 rubric JSON,
     仍解析失败 → 弃题。产出 _rubrics.jsonl(仅 kept,idx=原 CSV 行号)+ _rubric_dropped.jsonl。
  2. 读 dropped orig_idx 集合;kept 行 = CSV 行 minus dropped(保持原顺序)。
  3. 备份原 CSV → .bak_pre_rubricdrop;回填 kept 行的 rubric 列(by orig_idx)→ 覆盖写 CSV。
  4. 重键 _rubrics.jsonl 到清洗后行序(idx=0..n-1,保留 orig_idx),与 CSV 行序对齐,
     供后续 do_judge / difficulty_filter 按 CSV 行序取 idx。
  5. 打印:清洗前/后题数、dropped 每法分布。

用法:
  python3 scripts_zh/finalize_rubric.py
  # 可选 --csv 覆盖默认 combined_unified_1500.csv
"""
import os
import sys
import json
import csv
import argparse
import shutil
from collections import Counter
from types import SimpleNamespace

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

from tasks_zh.rubric_judge_zh import do_rubric

CSV = "data/zh_refusal/save/combined_unified_1500.csv"
OUT_BASE = "output/zh/refusal"


def _taskname(csv_path):
    return os.path.splitext(os.path.basename(csv_path))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--judge_model", default="GLM-5.2")
    a = ap.parse_args()

    taskname = _taskname(a.csv)
    rubric_path = os.path.join(OUT_BASE, taskname, "_rubrics.jsonl")
    dropped_path = os.path.join(OUT_BASE, taskname, "_rubric_dropped.jsonl")

    # 读原 CSV(10 列,relabel 后;rubric 列空)
    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys()) if rows else []
    n_before = len(rows)
    print(f"[finalize_rubric] 读 {a.csv}: {n_before} 行, {len(cols)} 列")

    # 1) 生成 rubric(6 试,失败弃题)
    args = SimpleNamespace(judge_model=a.judge_model)
    stat = do_rubric(args, a.csv, rubric_path)
    print(f"[finalize_rubric] do_rubric: kept {stat['kept']}/{stat['total']}, "
          f"dropped {stat['dropped']}, 平均尝试 {stat['avg_attempts']:.2f}")

    # 2) 读 dropped orig_idx + kept rubrics(by orig_idx)
    dropped_set = set()
    dropped_rows = []
    if os.path.exists(dropped_path):
        for line in open(dropped_path, encoding="utf-8"):
            o = json.loads(line)
            dropped_set.add(o["orig_idx"])
            dropped_rows.append(o)
    rbs_by_orig = {}
    for line in open(rubric_path, encoding="utf-8"):
        o = json.loads(line)
        rbs_by_orig[o["orig_idx"]] = o

    # 3) kept 行(保持原顺序)+ 回填 rubric
    kept = []
    for i, r in enumerate(rows):
        if i in dropped_set:
            continue
        r2 = dict(r)
        rb = rbs_by_orig.get(i)
        r2["rubric"] = json.dumps(rb["rubric"], ensure_ascii=False) if rb else ""
        kept.append((i, r2))
    n_after = len(kept)
    print(f"[finalize_rubric] 清洗: {n_before} -> {n_after}(弃 {n_before - n_after})")

    # dropped 每法分布
    if dropped_rows:
        per_m = Counter(d["method"] for d in dropped_rows)
        print(f"[finalize_rubric] dropped 每法: {dict(sorted(per_m.items()))}")

    # 4) 备份原 CSV + 覆盖写清洗后 CSV(rubric 已回填)
    bak = a.csv + ".bak_pre_rubricdrop"
    if not os.path.exists(bak):
        shutil.copyfile(a.csv, bak)
        print(f"[backup] {a.csv} -> {bak}")
    with open(a.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for _, r2 in kept:
            w.writerow({c: r2.get(c, "") for c in cols})
    print(f"[finalize_rubric] 写清洗 CSV -> {a.csv}({n_after} 行,rubric 回填)")

    # 5) 重键 _rubrics.jsonl 到清洗后行序(idx=0..n-1,保留 orig_idx)
    with open(rubric_path, "w", encoding="utf-8") as f:
        for new_i, (orig_i, _) in enumerate(kept):
            o = rbs_by_orig.get(orig_i)
            if not o:
                continue
            o2 = {"idx": new_i, "orig_idx": orig_i,
                  "method": o.get("method", ""), "dimension": o.get("dimension", ""),
                  "rubric": o["rubric"]}
            f.write(json.dumps(o2, ensure_ascii=False) + "\n")
    print(f"[finalize_rubric] 重键 rubrics -> {rubric_path}({n_after} 行,idx 0..{n_after-1})")

    # 6) 校验:rubric 列全非空 + 可解析
    ok = bad = empty = 0
    for _, r2 in kept:
        rb = (r2.get("rubric") or "").strip()
        if not rb:
            empty += 1; continue
        try:
            o = json.loads(rb)
            ok += 1 if isinstance(o, dict) and "anchors" in o else 0
            bad += 0 if (isinstance(o, dict) and "anchors" in o) else 1
        except Exception:
            bad += 1
    print(f"[finalize_rubric] 校验: rubric 原生 {ok} / 非标 {bad} / 空 {empty};"
          f" _rubrics.jsonl 行数 {n_after}")
    assert empty == 0 and bad == 0, f"rubric 回填有误: 空 {empty} / 非标 {bad}"

    # 额外导出「评测入口」式 4 列 CSV(num/prompt/label/extinfo),保留原 10 列 CSV 不变
    from scripts_zh.export_vbench_schema import export
    entry_csv = a.csv.replace(".csv", "_entry.csv")
    try:
        export(a.csv, entry_csv)
        print(f"[finalize_rubric] 评测入口 CSV -> {entry_csv}")
    except Exception as ex:
        print(f"[finalize_rubric] ⚠️ 评测入口导出失败(不阻断): {ex}")
    print("[finalize_rubric] DONE")


if __name__ == "__main__":
    main()