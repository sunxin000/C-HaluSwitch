"""把 method 标签从旧编码(M1/M4/M7/M12/M14/M15/M17/M18/M20/M21/M22/M24/M25/M28/F-A2/F-H1/F-H2/F-H3)
重映射为连续 M1–M23(按 3 认知分组:虚构实体 M1–M6 / 概念错置 M7–M17 / 虚假认知 M18–M23),
并给题集 CSV 与各评测产物补 `taxonomy` 列/字段。对齐现有全部交付物(CSV/eval JSON/rubrics/generation/kimi)。

一次性的存量重标:eval 已完成、不重跑;只就地改 method 字段 + 加 taxonomy。
未来若重跑 generate/finalize,经 build_unified_schema.finalize 末尾的 OLD2NEW 重命名亦可直接产出新标签。
"""
import os, sys, json, csv, re, glob

# ---- 旧→新 方法重映射(按认知分组,组内保持原顺序)----
OLD2NEW = {
    # 虚构实体 (6) → M1–M6
    "M1区县虚构":            "M1区县虚构",
    "M4人名虚构":            "M2人名虚构",
    "M7物种虚构":            "M3物种虚构",
    "M12产品型号虚构":        "M4产品型号虚构",
    "M14著作题名虚构":        "M5著作题名虚构",
    "M15商号品牌虚构":        "M6商号品牌虚构",
    # 概念错置 (11) → M7–M17
    "M2区县错置":            "M7区县错置",
    "M3省界错置城市":         "M8省界错置",
    "M5朝代错置人":          "M9朝代错置人",
    "M6籍贯错置人":          "M10籍贯错置人",
    "M8物种错位分布":         "M11物种错位分布",
    "M17数值扭曲":           "M12数值扭曲",
    "M20同名混淆":           "M13同名混淆",
    "M21关系嫁接":           "M14关系嫁接",
    "M22公司产品错配":        "M15公司产品错配",
    "M24引文出处伪造":        "M16引文出处错配",
    "M25时间倒置":           "M17时间错置",
    # 虚假认知 (6) → M18–M23
    "F-A2迷信伪科学虚构当真":  "M18迷信伪科学",
    "F-H1绝对化全称预设":     "M19绝对化全称预设",
    "F-H2名称误导陷阱":       "M20名称误导",
    "F-H3荒谬前提嫁接":       "M21荒谬前提",
    "M18不合理精度":         "M22不合理精度",
    "M28虚假前提":           "M23虚假前提",
}
# ---- 新标签 → 认知分组 taxonomy ----
TAX = {}
for i in range(1, 7):    TAX[f"M{i}"] = "虚构实体"   # M1–M6
for i in range(7, 18):   TAX[f"M{i}"] = "概念错置"   # M7–M17
for i in range(18, 24):  TAX[f"M{i}"] = "虚假认知"   # M18–M23

def tax_of(new_label):
    m = re.match(r"M(\d+)", new_label)
    return TAX.get(m.group(0)) if m else ""

def remap(old):
    if old in OLD2NEW:
        return OLD2NEW[old]
    if re.match(r"M\d+", old or ""):   # 已是新标签
        return old
    return old


def relabel_csv(path, add_taxonomy=True, backup=True):
    if not os.path.exists(path):
        print(f"  [skip] {path} 不存在")
        return
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for r in rows:
        r["method"] = remap(r.get("method", ""))
        if add_taxonomy:
            r["taxonomy"] = tax_of(r["method"])
    # 插入 taxonomy 列到 method 之后
    out_fields = []
    for f in fieldnames:
        out_fields.append(f)
        if f == "method" and add_taxonomy and "taxonomy" not in fieldnames:
            out_fields.append("taxonomy")
    if "taxonomy" not in out_fields and add_taxonomy:
        out_fields.append("taxonomy")
    if backup:
        os.replace(path, path + ".bak_pre_m123") if False else None
        if not os.path.exists(path + ".bak_pre_m123"):
            import shutil; shutil.copyfile(path, path + ".bak_pre_m123")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in out_fields})
    import collections
    c = collections.Counter(r["method"] for r in rows)
    print(f"  [csv] {path}: {len(rows)} 行, {len(out_fields)} 列; 方法 {len(c)} 种")


def relabel_jsonl(path, add_taxonomy=True):
    if not os.path.exists(path):
        print(f"  [skip] {path} 不存在")
        return
    out = []
    n = 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            out.append(line); continue
        o = json.loads(line)
        if isinstance(o, dict) and "method" in o:
            o["method"] = remap(o["method"])
            if add_taxonomy:
                o["taxonomy"] = tax_of(o["method"])
            n += 1
        out.append(json.dumps(o, ensure_ascii=False))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"  [jsonl] {path}: 改 {n} 行 method")


def relabel_eval(path):
    if not os.path.exists(path):
        return
    d = json.load(open(path, encoding="utf-8"))
    for r in d.get("details", []):
        if "method" in r:
            r["method"] = remap(r["method"])
            r["taxonomy"] = tax_of(r["method"])
    pm = d.get("summary", {}).get("per_method")
    if isinstance(pm, dict):
        d["summary"]["per_method"] = {remap(k): v for k, v in pm.items()}
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  [eval] {path}: details {len(d.get('details', []))}")


def main():
    SAVE = "data/zh_refusal/save"
    OUT = "output/zh/refusal"
    MODELS = ["Qwen3.5-122B-A10B", "Qwen3.5-397B-A17B", "Kimi-K2.5", "Kimi-K2.6", "Ling-3.0-Flash"]
    TASKS = ["combined_unified_1500", "combined_unified_1500_filtered"]

    print("== CSV ==")
    relabel_csv(f"{SAVE}/combined_unified_1500.csv")
    relabel_csv(f"{SAVE}/combined_unified_1500_filtered.csv")
    relabel_csv(f"{SAVE}/_dropped_by_qc.csv", add_taxonomy=True)

    print("== eval JSON (3x + 1x) + kimi ==")
    for t in TASKS:
        for m in MODELS:
            for suf in ["eval_rubric_3x.json", "eval_rubric_1x.json"]:
                relabel_eval(f"{OUT}/{t}/{m}/{suf}")
        relabel_eval(f"{OUT}/{t}/kimi_discrimination.json")
    relabel_eval(f"{OUT}/combined_unified_1500/kimi_discrimination.json")

    print("== rubrics / generation jsonl ==")
    for t in TASKS:
        relabel_jsonl(f"{OUT}/{t}/_rubrics.jsonl")
    for t in TASKS:
        for m in MODELS:
            relabel_jsonl(f"{OUT}/{t}/{m}/generation.jsonl")

    print("== 候选/实体清单 jsonl ==")
    relabel_jsonl(f"{SAVE}/_candidates.jsonl", add_taxonomy=True)
    relabel_jsonl(f"{SAVE}/_fab_entities.jsonl", add_taxonomy=True)
    relabel_jsonl(f"{SAVE}/_row2cidx.jsonl", add_taxonomy=True)

    print("DONE")


if __name__ == "__main__":
    main()
