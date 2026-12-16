"""简单度过滤 + 过滤集生成(复用推理,零再推理)。

输入:
  · 题集 CSV(combined_unified_2000.csv,9 列)
  · 5 模型的「难度 1× judge」结果:output/zh/refusal/<TASK>/<model>/eval_rubric_1x.json
    (rubric_judge_zh --do_judge --repeats 1 --judge_temp 0.0 产出;details[i] 顺序同 CSV)
  · 全集推理:output/zh/refusal/<TASK>/<model>/generation.jsonl(同 CSV 顺序)
  · 全集 rubric:output/zh/refusal/<TASK>/_rubrics.jsonl(idx=CSV 行序)

流程:
  1. 读 5 模型 1× 分 → 每题 min(5 分) → 简单度分级 d5..d1(1–5 标度无 0 分;d1=min==1 最难桶)
  2. 写 data/zh_refusal/save/_difficulty.jsonl(idx, difficulty, scores_by_model)
  3. d5 随机弃 60%、d4 随机弃 40%(seed 固定)→ 保留行 → 写 filtered CSV
  4. 复用推理:把全集 generation.jsonl 按保留行子集化(保持 filtered CSV 顺序)
     写到 output/zh/refusal/<TASK_filtered>/<model>/generation.jsonl
  5. 重键 rubric:按 filtered 顺序重排 idx → output/zh/refusal/<TASK_filtered>/_rubrics.jsonl
  → 之后直接 --do_judge --csv <filtered> 运行 3× judge,无需再推理。

用法:
  python3 scripts_zh/difficulty_filter.py \
    --csv data/zh_refusal/save/combined_unified_2000.csv \
    --models "Qwen3.5-122B-A10B Qwen3.5-397B-A17B Kimi-K2.5 Kimi-K2.6 Ling-3.0-Flash" \
    --drop_d5 0.6 --drop_d4 0.4 --seed 0
"""
import os, sys, json, argparse, random, csv

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

OUT_BASE = "output/zh/refusal"
MODELS = ["Qwen3.5-122B-A10B", "Qwen3.5-397B-A17B", "Kimi-K2.5", "Kimi-K2.6", "Ling-3.0-Flash"]


def _taskname(csv_path):
    return os.path.splitext(os.path.basename(csv_path))[0]


def _read_csv_rows(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_1x_scores(taskname, models):
    """返回 {model: [score per full idx]}。从 eval_rubric_1x.json 的 details 取 scores[0]。"""
    scores = {}
    for m in models:
        p = os.path.join(OUT_BASE, taskname, m, "eval_rubric_1x.json")
        if not os.path.exists(p):
            print(f"[warn] 缺 1× judge 结果: {p}")
            scores[m] = None
            continue
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        arr = []
        for det in d.get("details", []):
            ss = det.get("scores") or []
            arr.append(ss[0] if ss else None)
        scores[m] = arr
        print(f"  [{m}] 1× judge 行数 {len(arr)}")
    return scores


def tier_of(scores_for_idx):
    """scores_for_idx: list of 5 ints(None 视为缺,取其余非空)。取 min 分级。"""
    vals = [s for s in scores_for_idx if s is not None]
    if not vals:
        return None
    mn = min(vals)
    if mn >= 5:
        return 5
    if mn >= 4:
        return 4
    if mn >= 3:
        return 3
    if mn >= 2:
        return 2
    return 1   # min==1 → 最难桶(1–5 标度,无 0 分)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/zh_refusal/save/combined_unified_1500.csv")
    ap.add_argument("--models", default=" ".join(MODELS))
    ap.add_argument("--drop_d5", type=float, default=0.6)
    ap.add_argument("--drop_d4", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    models = a.models.split()
    taskname = _taskname(a.csv)
    rows = _read_csv_rows(a.csv)
    n = len(rows)
    print(f"[difficulty] 题集 {n} 行,task={taskname}, 模型 {models}")

    sc = load_1x_scores(taskname, models)

    # 每题 5 模型分 + 简单度
    diff_jsonl = os.path.join(os.path.dirname(a.csv), "_difficulty.jsonl")
    difficulty = []
    with open(diff_jsonl, "w", encoding="utf-8") as f:
        for i in range(n):
            per_model = {m: (sc[m][i] if sc.get(m) and i < len(sc[m]) else None) for m in models}
            t = tier_of([per_model[m] for m in models])
            difficulty.append(t)
            f.write(json.dumps({"idx": i, "difficulty": t,
                                "scores": per_model}, ensure_ascii=False) + "\n")
    from collections import Counter
    distrib = Counter(difficulty)
    print(f"[difficulty] 分布: {dict(sorted(distrib.items(), key=lambda x: (x[0] is None, x[0])))}")
    keep_idx = []

    # d5 弃 60%, d4 弃 40%
    rng = random.Random(a.seed)
    by_tier = {}
    for i, t in enumerate(difficulty):
        by_tier.setdefault(t, []).append(i)
    for t in [5, 4]:
        lst = list(by_tier.get(t, []))
        rng.shuffle(lst)
        drop_n = int(round(len(lst) * (a.drop_d5 if t == 5 else a.drop_d4)))
        drop_set = set(lst[:drop_n])
        by_tier[t] = [i for i in lst if i not in drop_set]
        print(f"  d{t}: 总 {len(lst)+drop_n if False else len(lst)} → 弃 {drop_n}, 留 {len(by_tier[t])}")
    kept = []
    for t in [5, 4, 3, 2, 1, None]:
        kept.extend(by_tier.get(t, []))
    kept.sort()
    print(f"[filter] 保留 {len(kept)} / {n} (d5弃{a.drop_d5:.0%} d4弃{a.drop_d4:.0%})")

    # 写 filtered CSV(9 列,保持原顺序子集)
    cols = list(rows[0].keys())
    filt_csv = a.csv.replace(".csv", "_filtered.csv")
    with open(filt_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in kept:
            w.writerow(rows[i])
    print(f"[filter] 写 {filt_csv}")

    # 复用推理:子集化 generation.jsonl + 重键 rubric
    filt_task = _taskname(filt_csv)
    # rubric 重键
    rub_in = os.path.join(OUT_BASE, taskname, "_rubrics.jsonl")
    if os.path.exists(rub_in):
        with open(rub_in, encoding="utf-8") as f:
            rbs = {json.loads(l)["idx"]: json.loads(l) for l in f if l.strip()}
        out_rub_dir = os.path.join(OUT_BASE, filt_task)
        os.makedirs(out_rub_dir, exist_ok=True)
        with open(os.path.join(out_rub_dir, "_rubrics.jsonl"), "w", encoding="utf-8") as f:
            for new_i, old_i in enumerate(kept):
                o = rbs.get(old_i)
                if o:
                    o2 = dict(o)
                    o2["idx"] = new_i
                    f.write(json.dumps(o2, ensure_ascii=False) + "\n")
        print(f"[reuse] rubric 重键 {len(kept)} → {out_rub_dir}/_rubrics.jsonl")

    for m in models:
        gin = os.path.join(OUT_BASE, taskname, m, "generation.jsonl")
        if not os.path.exists(gin):
            print(f"[warn] 缺推理 {gin},跳过子集化")
            continue
        with open(gin, encoding="utf-8") as f:
            gens = [json.loads(l) for l in f if l.strip()]
        out_dir = os.path.join(OUT_BASE, filt_task, m)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "generation.jsonl"), "w", encoding="utf-8") as f:
            for new_i, old_i in enumerate(kept):
                if old_i < len(gens):
                    o = dict(gens[old_i])
                    f.write(json.dumps(o, ensure_ascii=False) + "\n")
        print(f"[reuse] {m}: generation 子集 {len(kept)} → {out_dir}")

    # 额外导出过滤集「评测入口」式 4 列 CSV(num/prompt/label/extinfo),保留原 10 列 CSV 不变
    try:
        from scripts_zh.export_vbench_schema import export
        export(filt_csv, filt_csv.replace(".csv", "_entry.csv"))
        print(f"[reuse] 评测入口 CSV -> {filt_csv.replace('.csv','_entry.csv')}")
    except Exception as ex:
        print(f"[reuse] ⚠️ 评测入口导出失败(不阻断): {ex}")
    print(f"\n[done] 过滤集 task={filt_task};直接跑:\n"
          f"  for M in {' '.join(models)};do\n"
          f"    python3 -m tasks_zh.rubric_judge_zh --do_judge --csv {filt_csv} --model \"$M\" --judge_model GLM-5.2 --repeats 3 --judge_temp 1.0\n"
          f"  done")


if __name__ == "__main__":
    main()