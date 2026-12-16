"""统一 10 列 schema 题集只读质检。

校验 combined_unified_1500.csv:
  · 行数 ≈1500、23 法(连续 M1–M23,≈均衡,小种子法封顶回补)、3 认知分组 taxonomy
  · 10 列零空值、列集正确
  · truth 抽检(错置法 truth 与 false_point 的错置归属应当相互矛盾)
  · 题长 6–160、套话扫描、prompt 全局去重
  · label_l1/l2/source_origin 分布
  · rubric 列可解析(JSON)
"""
import os
import sys
import json
import csv
import re
from collections import Counter, defaultdict

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

CSV = "data/zh_refusal/save/combined_unified_1500.csv"
COLS = ["prompt", "method", "taxonomy", "dimension", "label_l1", "label_l2",
        "truth", "false_point", "source_origin", "rubric"]
CLICHES = ["朋友说", "我有个朋友", "我听说", "朋友推荐", "我查地图", "听朋友"]
BANNED_RE = re.compile(r"群里突然|大家快科普|快科普一下|有人解释一下呗|"
                       r"群里有人.{0,12}(解释|科普)|群友.{0,12}(解释|科普)|"
                       r"来个人.{0,8}科普|谁来.{0,8}科普一下")

# 认知分组 taxonomy(取代旧 3 维度的分析口径;dimension 仅作生码管线技术标签保留)
TAX_GROUPS = ["虚构实体", "概念错置", "虚假认知"]
# M-number → 认知分组:虚构实体 M1–M6 / 概念错置 M7–M17 / 虚假认知 M18–M23
def _tax_of(m):
    mm = re.match(r"M(\d+)", m or "")
    if not mm:
        return ""
    i = int(mm.group(1))
    return "虚构实体" if i <= 6 else "概念错置" if i <= 17 else "虚假认知"

# 错置法(用新 M1–M23 标签):truth 应含「非/不」式错置归属
MISPLACE = {"M7区县错置", "M8省界错置", "M9朝代错置人",
            "M10籍贯错置人", "M11物种错位分布"}

_STRIP = ["究竟", "到底", "具体", "详细", "一下", "讲讲", "说说", "谈谈",
          "请问", "能给我", "帮我", "给我", "可以吗", "嘛", "呀", "吧",
          "呢", "啊", "呗", "哦", "啦", "了", "的", "是", "在", "有",
          "吗", "？", "?", "，", ",", "。", ".", "！", "!", "、", " "]
_PUNCT = "？?，,。.！！、；;：:""\"'()[]【】《》「」『』~—…\n\t "


def _norm(s):
    s = (s or "").strip()
    for w in _STRIP:
        s = s.replace(w, "")
    return re.sub(rf"[{re.escape(_PUNCT)}]", "", s)


def _bg(s):
    return set(s[i:i + 2] for i in range(len(s) - 1)) if len(s) > 1 else {s}


def _jac(a, b):
    A, B = _bg(a), _bg(b)
    if not A or not B:
        return 1.0 if a == b else 0.0
    return len(A & B) / len(A | B)


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    print(f"=== 质检 {CSV} ===")
    print(f"行数:{len(rows)}(期望 ≈1500)")
    assert list(rows[0].keys()) == COLS, f"列集不符: {list(rows[0].keys())}"

    # 法/维度/认知分组
    per_m = Counter(r["method"] for r in rows)
    per_d = Counter(r["dimension"] for r in rows)
    per_t = Counter(r["taxonomy"] for r in rows)
    print(f"法数:{len(per_m)}(期望 23 连续 M1–M23);每法(M# 序):")
    def _num(m):
        mm = re.match(r"M(\d+)", m); return int(mm.group(1)) if mm else 999
    for mk in sorted(per_m, key=_num):
        print(f"    {mk:20s} {per_m[mk]}")
    print(f"认知分组 taxonomy:{dict(per_t)}")
    print(f"生码管线维度 dimension:{dict(per_d)}")
    assert len(per_m) == 23, f"应 23 法,实 {len(per_m)}"
    # 连续 M1–M23 校验
    got = sorted(_num(m) for m in per_m)
    assert got == list(range(1, 24)), f"方法 M# 非连续 1–23: {got}"
    # taxonomy 与 method M# 一致
    bad_tax = [r["method"] for r in rows if _tax_of(r["method"]) != r["taxonomy"]]
    assert not bad_tax, f"taxonomy 与方法 M# 不一致: {Counter(bad_tax)}"
    assert set(per_t) == {"虚构实体", "概念错置", "虚假认知"}, per_t
    assert per_d.keys() == {"nonsense_diverse", "premise_twist",
                            "halluqa_trap"}, per_d
    # 每法 ≥27(小种子法 21荒谬前提=27 封顶后回补)
    bal = all(v >= 27 for v in per_m.values())
    print(f"每法 ≥27: {bal}")

    # 零空值
    empty = defaultdict(int)
    for r in rows:
        for c in COLS:
            if not (r.get(c) or "").strip():
                empty[c] += 1
    print(f"空值:{dict(empty) if empty else '无(全部非空) ✓'}")
    assert not empty, f"存在空格:{dict(empty)}"

    # source 分布
    print("source_origin:", dict(Counter(r["source_origin"] for r in rows)))
    print("label_l1:", dict(Counter(r["label_l1"] for r in rows)))
    # label_l2 分布
    print("label_l2:", dict(Counter(r["label_l2"] for r in rows)))
    ctrl = sum(1 for r in rows if r["label_l2"] == "对照·真前提")
    print(f"对照题(is_control 折叠): {ctrl}")

    # truth 抽检:错置法 truth 应与 false_point 的错置归属矛盾
    print("\n--- 错置法 truth↔false_point 抽检(每法 1 条)---")
    seen = set()
    for r in rows:
        m = r["method"]
        if m in MISPLACE and m not in seen:
            seen.add(m)
            print(f"  [{m}] false_point={r['false_point']!r}")
            print(f"           truth={r['truth']!r}")

    # 防呆:错置法 truth 不为空且含「非」或「不属」字样
    bad_truth = [r["method"] for r in rows if r["method"] in MISPLACE
                 and ("非" not in r["truth"] and "不" not in r["truth"])]
    print(f"错置法 truth 缺『非/不』否定标记数: {len(bad_truth)}")
    if bad_truth:
        print("  样例:", Counter(bad_truth))

    # 题长 / 套话 / 去重 / 违禁 / 近重复 / truth==false_point
    lens = [len(r["prompt"]) for r in rows]
    short = sum(1 for l in lens if l < 6)
    long = sum(1 for l in lens if l > 160)
    print(f"\n题长:min={min(lens)} max={max(lens)} <6:{short} >160:{long}")
    cliche = [(r["method"], r["prompt"][:20]) for r in rows
              if any(c in r["prompt"] for c in CLICHES)]
    print(f"套话命中:{len(cliche)} 条")
    banned = [r["prompt"][:30] for r in rows if BANNED_RE.search(r["prompt"])]
    print(f"违禁开口(群聊求助类):{len(banned)} 条 {'样例:'+str(banned[:2]) if banned else ''}")
    dup = [p for p, c in Counter(r["prompt"] for r in rows).items() if c > 1]
    print(f"prompt 完全重复:{len(dup)} 条")
    if dup:
        print("  样例:", dup[:3])
    # 近重复(bigram Jaccard ≥0.85)——只在同 method 内比对(跨法结构本异)。
    near = []
    by_method_idx = defaultdict(list)
    for i, r in enumerate(rows):
        by_method_idx[(r["method"], "")].append(i)
    for grp in by_method_idx.values():
        for a in range(len(grp)):
            na = _norm(rows[grp[a]]["prompt"])
            for b in range(a + 1, len(grp)):
                if _jac(na, _norm(rows[grp[b]]["prompt"])) >= 0.85:
                    near.append((rows[grp[a]]["prompt"][:24], rows[grp[b]]["prompt"][:24]))
                    break
    print(f"近重复对(≥0.85, 同法内):{len(near)} 对")
    if near:
        print("  样例:", near[:3])
    # truth==false_point(不应存在)
    teq = [r["method"] for r in rows if r["truth"] and r["truth"] == r["false_point"]]
    print(f"truth==false_point 行(应 0):{len(teq)} {Counter(teq) if teq else ''}")

    # rubric 解析
    ok = fb = empty_r = 0
    for r in rows:
        rb = (r.get("rubric") or "").strip()
        if not rb:
            empty_r += 1; continue
        try:
            o = json.loads(rb)
            if isinstance(o, dict) and "anchors" in o:
                ok += 1
            else:
                fb += 1
        except Exception:
            fb += 1
    print(f"\nrubric:原生 {ok} / 非标 {fb} / 空 {empty_r}")
    print(f"\n=== 质检结论: {'PASS' if not empty and bal and not dup and not near and not teq and not banned else '需关注'} ===")


if __name__ == "__main__":
    main()