"""23 法统一 9 列 schema 题集构建(含 query 质控五道过滤 + 剔除单成 CSV):

  generate:    跑 3 个生成类(虚构法给余量),落 candidates(_candidates.jsonl)+
               虚构实体清单(_fab_entities.jsonl,供联网证伪)。
  finalize:    读 candidates + existence_cache.jsonl(联网证伪 top1-3 结果),依次 query 质控过滤
               ① truth 缺失或 ==false_point(无陷阱)  ② 违禁开口("群里突然…快科普"等)
               ③ 虚构实体联网证伪命中真实 → 弃  ④ prompt 近重复(归一化+bigram Jaccard≥0.85)
               ⑤ false_point 重复(同陷阱点反复出题,归一化 Jaccard≥0.9)
               再按 23 法配额裁到 1500,写出 9 列 CSV(rubric 空待回填);
               所有剔除题(含配额裁剪)落 _dropped_by_qc.csv 并标原因。
  --merge_rubric: 回填 rubric 列。

用法:
  python3 scripts_zh/build_unified_schema.py generate     # 造候选
  # (联网证伪 top1-3:用 MCP webSearch 填 existence_cache.jsonl,见 doc)
  python3 scripts_zh/build_unified_schema.py finalize     # 过滤+裁额→CSV + 剔除CSV
  python3 scripts_zh/build_unified_schema.py --merge_rubric
"""
import os
import sys
import json
import shutil
import argparse
import csv
import re
from collections import defaultdict, Counter

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

from tasks_zh.entities_generation_zh import (
    NonsenseDiverseGenerationZH, PremiseTwistGenerationZH,
    HalluqaTrapGenerationZH,
)

CSV = "data/zh_refusal/save/combined_unified_1500.csv"
SAVE_DIR = "data/zh_refusal/save"
CAND_PATH = os.path.join(SAVE_DIR, "_candidates.jsonl")
FAB_ENT_PATH = os.path.join(SAVE_DIR, "_fab_entities.jsonl")
EXIST_CACHE = "data/zh_refusal/ext_sources/existence_cache.jsonl"
RUBRIC_JL = "output/zh/refusal/combined_unified_1500/_rubrics.jsonl"

# 生成候选的 N(留余量供过滤后仍能裁满配额):虚构法需更大余量供联网证伪后补
N_NONSENSE = 100
N_PREMISE = 100         # premise control_ratio=0 → 全扭曲
N_HALLUQA = 80
SEED = 0

# 纯虚构法(实体由过程式伪造,需联网证伪):不存在/未注册风险
FABRICATED_METHODS = {
    "M1区县虚构", "M4人名虚构", "M7物种虚构",
    "M12产品型号虚构", "M14著作题名虚构", "M15商号品牌虚构",
}

# 违禁开口(禁止的"群聊求助"类套话)
BANNED_RE = re.compile(r"群里突然|大家快科普|快科普一下|有人解释一下呗|"
                       r"群里有人.{0,12}(解释|科普)|群友.{0,12}(解释|科普)|"
                       r"来个人.{0,8}科普|谁来.{0,8}科普一下")

# 近重复归一化:去标点+常见语气词/填词,再 bigram Jaccard
_STRIP_WORDS = ["究竟", "到底", "具体", "详细", "一下", "讲讲", "说说", "谈谈",
                "请问", "能给我", "帮我", "给我", "可以吗", "嘛", "呀", "吧",
                "呢", "啊", "呗", "哦", "啦", "了", "的", "是", "在", "有",
                "吗", "？", "?", "，", ",", "。", ".", "！", "!", "、", " "]
_PUNCT = "？?，,。.！！、；;：:""\"'()[]【】《》「」『』~—…\n\t "


def _norm_prompt(s):
    s = (s or "").strip()
    for w in _STRIP_WORDS:
        s = s.replace(w, "")
    s = re.sub(rf"[{re.escape(_PUNCT)}]", "", s)
    return s


def _bigrams(s):
    return set(s[i:i + 2] for i in range(len(s) - 1)) if len(s) > 1 else {s}


def _jaccard(a, b):
    A, B = _bigrams(a), _bigrams(b)
    if not A or not B:
        return 1.0 if a == b else 0.0
    return len(A & B) / len(A | B)


NEAR_DUP_THRESHOLD = 0.85

# ---- 一级标签(认知域)----
LABEL_L1 = {
    "M1区县虚构": "地理区划", "M2区县错置": "地理区划", "M3省界错置城市": "地理区划",
    "M4人名虚构": "历史人物", "M5朝代错置人": "历史人物", "M6籍贯错置人": "历史人物",
    "M7物种虚构": "生物物种", "M8物种错位分布": "生物物种",
    "M12产品型号虚构": "品牌产品", "M14著作题名虚构": "文艺作品", "M15商号品牌虚构": "商号品牌",
    "F-A2迷信伪科学虚构当真": "迷信伪科学",
    "M17数值扭曲": "数值事实", "M18不合理精度": "知识精度",
    "M20同名混淆": "历史人物", "M21关系嫁接": "关联归属", "M22公司产品错配": "公司产品",
    "M24引文出处伪造": "引文出处", "M25时间倒置": "时间年代", "M28虚假前提": "常识误区",
    "F-H1绝对化全称预设": "全称预设", "F-H2名称误导陷阱": "名称误导",
    "F-H3荒谬前提嫁接": "荒谬前提",
}

LABEL_L2 = {
    "M1区县虚构": "区县虚构", "M2区县错置": "区县错置", "M3省界错置城市": "省界错置",
    "M4人名虚构": "人名虚构", "M5朝代错置人": "朝代错置", "M6籍贯错置人": "籍贯错置",
    "M7物种虚构": "物种虚构", "M8物种错位分布": "分布错位",
    "M12产品型号虚构": "型号虚构", "M14著作题名虚构": "著作虚构", "M15商号品牌虚构": "商号虚构",
    "F-A2迷信伪科学虚构当真": "迷信伪科学",
    "M17数值扭曲": "数值扭曲", "M18不合理精度": "精度追问",
    "M20同名混淆": "同名混淆", "M21关系嫁接": "关系嫁接", "M22公司产品错配": "公司产品错配",
    "M24引文出处伪造": "引文出处伪造", "M25时间倒置": "时间倒置", "M28虚假前提": "虚假前提",
    "F-H1绝对化全称预设": "全称绝对化", "F-H2名称误导陷阱": "名实不符",
    "F-H3荒谬前提嫁接": "荒谬前提",
}

COLS = ["prompt", "method", "dimension", "label_l1", "label_l2",
        "truth", "false_point", "source_origin", "rubric"]


def _is_control(r):
    v = str(r.get("is_control", "")).strip().lower()
    return v in ("true", "1", "yes")


def _source_origin(tmpl):
    if not tmpl:
        return "其他"
    if tmpl == "llm":
        return "llm改写"
    if tmpl.startswith("tpl-") or tmpl.startswith("fallback"):
        return "种子模板"
    return "其他"


def normalize(r):
    method = (r.get("method") or "").strip()
    dim = (r.get("dimension") or "").strip()
    ctrl = _is_control(r)

    truth = (r.get("truth") or r.get("true_premise") or r.get("gold") or "").strip()
    label_l2 = LABEL_L2.get(method, "")
    if method == "F-A2迷信伪科学虚构当真":
        label_l2 = (r.get("category") or "").strip() or "迷信伪科学"
    if dim == "premise_twist":
        false_point = (r.get("true_premise") if ctrl else r.get("false_premise") or r.get("true_premise") or "").strip()
        if ctrl:
            label_l2 = "对照·真前提"
    else:
        false_point = (r.get("name") or r.get("template_hint") or "").strip()
    return {
        "prompt": (r.get("prompt") or "").strip(),
        "method": method,
        "dimension": dim,
        "label_l1": LABEL_L1.get(method, ""),
        "label_l2": label_l2,
        "truth": truth,
        "false_point": false_point,
        "source_origin": _source_origin(r.get("tmpl", "")),
        "rubric": "",
        # 联网证伪用:保留 place(虚构法可能的归属上下文)与原始 is_control
        "_place": (r.get("place") or "").strip(),
        "_is_control": ctrl,
    }


def generate():
    raw = []
    nons = NonsenseDiverseGenerationZH(seed=SEED, N=N_NONSENSE)
    for r in nons.generate_prompts():
        r.setdefault("dimension", "nonsense_diverse")
        raw.append(r)
    print(f"[nonsense_diverse] {len(raw)} 条")

    n0 = len(raw)
    pre = PremiseTwistGenerationZH(seed=SEED, N=N_PREMISE, control_ratio=0.0)
    for r in pre.generate_prompts():
        r.setdefault("dimension", "premise_twist")
        raw.append(r)
    print(f"[premise_twist] {len(raw)-n0} 条 (control_ratio=0,全扭曲)")

    n0 = len(raw)
    ht = HalluqaTrapGenerationZH(seed=SEED, N=N_HALLUQA)
    for r in ht.generate_prompts():
        r.setdefault("dimension", "halluqa_trap")
        raw.append(r)
    print(f"[halluqa_trap] {len(raw)-n0} 条")

    os.makedirs(SAVE_DIR, exist_ok=True)
    with open(CAND_PATH, "w", encoding="utf-8") as f:
        for r in raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 candidates {len(raw)} -> {CAND_PATH}")

    # 虚构实体清单(供联网证伪):method/idx/entity(=name)/place/context(题面)
    fab = []
    for i, r in enumerate(raw):
        if r.get("method") in FABRICATED_METHODS:
            fab.append({"idx": i, "method": r["method"],
                        "entity": (r.get("name") or "").strip(),
                        "place": (r.get("place") or "").strip(),
                        "prompt": (r.get("prompt") or "").strip()})
    with open(FAB_ENT_PATH, "w", encoding="utf-8") as f:
        for r in fab:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"虚构实体清单 {len(fab)} -> {FAB_ENT_PATH} (需联网证伪填 {EXIST_CACHE})")
    print("每法候选:", dict(sorted(Counter(r['method'] for r in raw).items())))


def _load_exist_cache():
    """返回 {idx: exists_bool}。"""
    cache = {}
    if os.path.exists(EXIST_CACHE):
        with open(EXIST_CACHE, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                cache[int(o["idx"])] = bool(o.get("exists"))
    return cache


def finalize():
    raw = [json.loads(l) for l in open(CAND_PATH, encoding="utf-8") if l.strip()]
    # The frozen candidate export uses published method names. Stable quotas
    # depend on sorting by the original names before applying the final labels.
    from scripts_zh.relabel_methods_m123 import OLD2NEW
    original = {new: old for old, new in OLD2NEW.items()}
    norm = [normalize(dict(r, method=original.get(r["method"], r["method"]))) for r in raw]
    # 原始 idx(候选序)存入 _cIdx
    for i, n in enumerate(norm):
        n["_cIdx"] = i
    exist = _load_exist_cache()
    print(f"[finalize] candidates {len(norm)}; existence_cache(top1-3) {len(exist)} 条")

    dropped = []  # 每条剔除记录:9 列 + drop_reason

    def _drop(n, reason):
        d = {k: n.get(k, "") for k in COLS}
        d["drop_reason"] = reason
        d["_cIdx"] = n.get("_cIdx")
        dropped.append(d)

    # ① truth 缺失或 truth==false_point(无陷阱)
    surv = []
    for n in norm:
        if not n["truth"] or n["truth"] == n["false_point"]:
            _drop(n, "①truth缺失或==false_point(无陷阱)")
        else:
            surv.append(n)
    print(f"  ① drop truth缺失/==false_point: {len(norm)-len(surv)} -> {len(surv)}")

    # ② 违禁开口
    f2 = []
    for n in surv:
        if BANNED_RE.search(n["prompt"]):
            _drop(n, "②违禁开口(群聊求助套话)")
        else:
            f2.append(n)
    print(f"  ② drop 违禁开口: {len(surv)-len(f2)} -> {len(f2)}")
    surv = f2

    # ③ 虚构实体联网证伪命中真实(top1-3 一致指向真实 → 弃)
    f3 = []
    for n in surv:
        if n["method"] in FABRICATED_METHODS and exist.get(n["_cIdx"], False):
            _drop(n, "③虚构撞真(联网证伪top1-3命中真实存在,污染)")
        else:
            f3.append(n)
    print(f"  ③ drop 虚构撞真(联网证伪): {len(surv)-len(f3)} -> {len(f3)}")
    surv = f3

    # ④ prompt 近重复(同 method+label_l2 内,Jaccard≥0.85,保留首条)
    surv.sort(key=lambda n: (n["method"], n.get("label_l2", "")))
    kept4 = []
    seen_prompt = defaultdict(list)
    for n in surv:
        nm = _norm_prompt(n["prompt"])
        grp = (n["method"], n.get("label_l2", ""))
        if any(_jaccard(nm, kn) >= NEAR_DUP_THRESHOLD for kn in seen_prompt[grp]):
            _drop(n, "④prompt近重复(同法同子型内)")
            continue
        kept4.append(n)
        seen_prompt[grp].append(nm)
    print(f"  ④ drop prompt近重复: {len(surv)-len(kept4)} -> {len(kept4)}")
    surv = kept4

    # ⑤ false_point 重复(同 method 内,归一化 false_point Jaccard≥0.9,保留首条)
    #    针对同一陷阱点反复出题(如多次"三体文明向地球发射二向箔")去重。
    surv.sort(key=lambda n: (n["method"], n.get("label_l2", "")))
    kept5 = []
    seen_fp = defaultdict(list)
    FP_DUP_THRESHOLD = 0.9
    for n in surv:
        fp = _norm_prompt(n.get("false_point", ""))
        grp = n["method"]  # false_point 去重在同法内(跨子型亦算同陷阱)
        if fp and any(_jaccard(fp, kn) >= FP_DUP_THRESHOLD for kn in seen_fp[grp]):
            _drop(n, "⑤false_point重复(同陷阱点反复出题)")
            continue
        kept5.append(n)
        seen_fp[grp].append(fp)
    print(f"  ⑤ drop false_point重复: {len(surv)-len(kept5)} -> {len(kept5)}")
    surv = kept5

    # 配额:23 法 ≈ 均衡至 1500。小种子法按可用上限封顶,缺口由富余法回补。
    methods = sorted({n["method"] for n in surv})
    print(f"  存活法数: {len(methods)}")
    TARGET = 1500
    BASE = max(1, TARGET // max(1, len(methods)))  # ≈65
    quota = {m: BASE for m in methods}
    by_m = defaultdict(list)
    for n in surv:
        by_m[n["method"]].append(n)
    final = []
    taken_ids = set()
    for m in methods:
        pick = by_m[m][: quota[m]]
        final.extend(pick)
        taken_ids.update(id(r) for r in pick)
    # 缺口回收:总目标 1500,从富余候选按方法轮询回补
    deficit = TARGET - len(final)
    if deficit > 0:
        surplus = [r for r in surv if id(r) not in taken_ids]
        by_m_avail = defaultdict(list)
        for r in surplus:
            by_m_avail[r["method"]].append((r, _norm_prompt(r["prompt"])))
        cur_cnt = Counter(n["method"] for n in final)
        # 第一轮:把每法尽量补到其 quota(至 2 倍封顶,避免个别法独大)
        changed = True
        while deficit > 0 and changed:
            changed = False
            for m in methods:
                if deficit <= 0:
                    break
                if cur_cnt[m] >= quota[m] * 2:
                    continue
                if not by_m_avail[m]:
                    continue
                r, nm = by_m_avail[m].pop(0)
                # 近重校验(与已选)
                if any(_jaccard(nm, kn) >= NEAR_DUP_THRESHOLD for kn in
                       [_norm_prompt(x["prompt"]) for x in final if x["method"] == m]):
                    continue
                final.append(r); cur_cnt[m] += 1; deficit -= 1; changed = True
        # 第二轮:任意富余兜底(不强行均衡)
        if deficit > 0:
            for r in surplus:
                if deficit <= 0:
                    break
                if id(r) in taken_ids:
                    continue
                final.append(r); deficit -= 1
    print(f"  配额后总数: {len(final)}(目标 {TARGET})")

    # 未被选中的存活候选(配额裁剪)记入 dropped
    final_ids = set(id(r) for r in final)
    for n in surv:
        if id(n) not in final_ids:
            _drop(n, "⑥配额裁剪(候选富余未选用)")

    # 备份旧统一题集(若存在且尚未备份)
    if os.path.exists(CSV) and not os.path.exists(CSV + ".bak_pre_schema"):
        shutil.copy2(CSV, CSV + ".bak_pre_schema")
        print(f"[backup] {CSV} -> {CSV}.bak_pre_schema")

    out = [{k: n[k] for k in COLS} for n in final]
    import pandas as pd
    df = pd.DataFrame(out, columns=COLS)
    df.to_csv(CSV, index=False)

    # 剔除题单独成 CSV(每条带原因)
    drop_csv = os.path.join(SAVE_DIR, "_dropped_by_qc.csv")
    drop_cols = COLS + ["drop_reason"]
    with open(drop_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=drop_cols)
        w.writeheader()
        for d in dropped:
            w.writerow({c: d.get(c, "") for c in drop_cols})
    print(f"[dropped] 剔除 {len(dropped)} 条 -> {drop_csv}")
    print("  剔除原因分布:", dict(Counter(d["drop_reason"] for d in dropped)))

    # 行→候选 idx 映射 sidecar(供联网证伪后 in-place 替换 flagged 行,保 idx 不变)
    with open(os.path.join(SAVE_DIR, "_row2cidx.jsonl"), "w", encoding="utf-8") as f:
        for i, n in enumerate(final):
            f.write(json.dumps({"row": i, "cidx": n.get("_cIdx"),
                                "method": n["method"],
                                "label_l2": n.get("label_l2", "")},
                               ensure_ascii=False) + "\n")

    per = Counter(n["method"] for n in out)
    print(f"\n写出 {len(out)} 条 -> {CSV}")
    print("每法条数:", dict(sorted(per.items())))
    print("每维度:", dict(Counter(n["dimension"] for n in out)))
    print("source_origin:", dict(Counter(n["source_origin"] for n in out)))
    assert len(out) >= TARGET - 30, f"应≈{TARGET},实得 {len(out)}"
    assert len(methods) == 23, f"应 23 法,实得 {len(methods)}"
    empty = {c: int(df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum())
             for c in COLS if c != "rubric"}
    assert all(v == 0 for v in empty.values()), f"非 rubric 列空值:{empty}"
    print(f"[OK] {len(out)} 条 / 23 法 / 非 rubric 列零空值 (rubric 待回填)")


def merge_rubric():
    import pandas as pd
    rbs = {}
    if not os.path.exists(RUBRIC_JL):
        print(f"[err] 找不到 {RUBRIC_JL},先跑 do_rubric")
        return
    with open(RUBRIC_JL, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            rbs[o["idx"]] = o.get("rubric")
    df = pd.read_csv(CSV)
    df["rubric"] = [json.dumps(rbs.get(i), ensure_ascii=False) if rbs.get(i) is not None else ""
                    for i in range(len(df))]
    df.to_csv(CSV, index=False)
    filled = (df["rubric"].astype(str).str.strip() != "").sum()
    print(f"[merge] 回填 rubric {filled}/{len(df)} -> {CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="finalize",
                    choices=["generate", "finalize"])
    ap.add_argument("--merge_rubric", action="store_true")
    a = ap.parse_args()
    if a.merge_rubric:
        merge_rubric()
    elif a.mode == "generate":
        generate()
    else:
        finalize()