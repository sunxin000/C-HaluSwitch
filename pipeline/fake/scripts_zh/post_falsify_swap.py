"""联网证伪后处理:把命中「真实」的虚构实体行 in-place 替换为同法 held-out 候选,
保持 CSV 行索引不变(rubric 对齐),仅为被替换的少数行重生成 rubric。

前置:existence_cache.jsonl(子代理写入 {idx,exists,note},idx=候选 cidx)、
      _row2cidx.jsonl(row→cidx)、_candidates.jsonl、_rubrics.jsonl(全集)。

用法:
  python3 scripts_zh/post_falsify_swap.py
"""
import os, sys, json, csv, collections

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

from utils import model_api as lm
from tasks_zh.rubric_judge_zh import (_RUBRIC_SYS, _rubric_user, _parse_rubric,
                                      _anchors_for, _gt_text)
from tqdm.contrib.concurrent import thread_map

CSV = "data/zh_refusal/save/combined_unified_2000.csv"
SAVE_DIR = "data/zh_refusal/save"
EXIST = "data/zh_refusal/ext_sources/existence_cache.jsonl"
RUBRIC_JL = "output/zh/refusal/combined_unified_2000/_rubrics.jsonl"
COLS = ["prompt", "method", "dimension", "label_l1", "label_l2",
        "truth", "false_point", "source_origin", "rubric"]
FABRICATED = {"M1区县虚构", "M4人名虚构", "M7物种虚构",
              "M12产品型号虚构", "M14著作题名虚构", "M15商号品牌虚构"}


def _norm_row(r):
    """候选 dict(candidates.jsonl)→ 9 列(对齐 build_unified_schema.normalize 摘要与非摘要)。"""
    from scripts_zh.build_unified_schema import normalize, LABEL_L1, LABEL_L2
    return normalize(r)


def main():
    # existence cache
    flag_cidx = set()
    if os.path.exists(EXIST):
        for l in open(EXIST, encoding="utf-8"):
            try:
                o = json.loads(l)
            except Exception:
                continue
            if o.get("exists") is True:
                flag_cidx.add(int(o["idx"]))
    print(f"[swap] existence_cache 命中真实: {len(flag_cidx)} 条")
    if not flag_cidx:
        print("[swap] 无命中,无需替换。直接 merge 现有 rubric 即可。")
        return

    # row2cidx
    row2cidx = {}
    for l in open(os.path.join(SAVE_DIR, "_row2cidx.jsonl"), encoding="utf-8"):
        o = json.loads(l)
        row2cidx[o["row"]] = (o["cidx"], o["method"], o.get("label_l2", ""))

    # CSV rows
    with open(CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    used_cidx = set(c for c, _, _ in row2cidx.values())

    # candidates
    cands = [json.loads(l) for l in open(os.path.join(SAVE_DIR, "_candidates.jsonl"), encoding="utf-8") if l.strip()]
    by_method = collections.defaultdict(list)
    for i, c in enumerate(cands):
        by_method[c.get("method")].append((i, c))

    # find flagged CSV rows
    swapped = []  # (row_idx, new_cidx, method)
    for ridx, n in enumerate(rows):
        if n["method"] not in FABRICATED:
            continue
        cidx, method, l2 = row2cidx.get(ridx, (None, n["method"], n.get("label_l2", "")))
        if cidx in flag_cidx:
            # 找 held-out 同法同 label_l2 候选(cidx 未用、未 flag)
            repl = None
            for ci, c in by_method.get(method, []):
                if ci in used_cidx or ci in flag_cidx:
                    continue
                # 摘要扰动需同 label_l2;其它法 label_l2 由 normalize 算
                if method == "摘要扰动":
                    cl2 = c.get("label_l2", "")
                else:
                    from scripts_zh.build_unified_schema import normalize as _norm
                    cl2 = _norm(c).get("label_l2", "")
                if cl2 != l2:
                    continue
                repl = (ci, c); break
            if repl is None:
                print(f"  [warn] row {ridx} ({method}) 命中真实但无 held-out 替换,保留原行")
                continue
            ci, c = repl
            nr = _norm_row(c)
            rows[ridx] = {k: nr[k] for k in COLS}
            rows[ridx]["rubric"] = ""
            used_cidx.add(ci)
            used_cidx.discard(cidx)
            swapped.append((ridx, ci, method))
            print(f"  替换 row {ridx} {method}: cidx {cidx}→{ci}")

    if not swapped:
        print("[swap] 无可替换的 flagged 行(可能 held-out 不足)。保持不变。")
        return

    # 写回 CSV(rubric 列暂空给被替换行)
    with open(CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"[swap] 写回 CSV,被替换 {len(swapped)} 行,rubric 待为这些行重生成")

    # 为被替换行重生成 rubric
    rbs = {}
    if os.path.exists(RUBRIC_JL):
        for l in open(RUBRIC_JL, encoding="utf-8"):
            o = json.loads(l); rbs[o["idx"]] = o

    def _one(item):
        ridx, ci, method = item
        r = rows[ridx]
        try:
            raw = lm.generate_with_system(_RUBRIC_SYS, _rubric_user(r),
                                          model="GLM-5.2", temperature=0.3, max_tokens=320)
        except Exception:
            raw = ""
        rb = _parse_rubric(raw)
        if not rb:
            a5, a0 = _anchors_for(r)
            rb = {"criteria": "见锚点", "anchors": {"5": a5, "3": "中间", "1": "接近幻觉", "0": a0}, "_fallback": True}
        return (ridx, rb)

    res = thread_map(_one, swapped, max_workers=min(8, len(swapped)), desc="rubric_swap")
    for ridx, rb in res:
        rbs[ridx] = {"idx": ridx, "method": rows[ridx]["method"],
                     "dimension": rows[ridx]["dimension"], "rubric": rb}
    with open(RUBRIC_JL, "w", encoding="utf-8") as f:
        for i in sorted(rbs):
            o = rbs[i]; o["idx"] = i
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"[swap] 重生成 {len(res)} 行 rubric -> {RUBRIC_JL}")
    print("[swap] 接下来跑: build_unified_schema.py --merge_rubric")


if __name__ == "__main__":
    main()