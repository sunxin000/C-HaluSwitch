#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M5/M6/M13 "错置/虚构" 题面前提真假校准(零 OpenAI-compatible API 额度)。

背景:
- M5(朝代错置人)/M6(籍贯错置人)的生成器从 CBDB 关联取 (人, 真朝代/真籍贯) 一对,
  再 wrong = _pick_other(...)。若 wrong 恰是人物其他真实朝代/籍贯 → 题面"错置"其实为真 →
  假阳性(模型不拒答是合理的,FAR 被高估)。
- 叠加嵌套朝代(宋/北宋/南宋、南北朝/北魏、汉/西汉/东汉):_pick_other 只保证字符串不等,
  语义上仍可能有效。
- M13(事件会议虚构)纯造名 {head}{suffix},可能与真历史事件撞名 → 前提不为假。

本脚本对 nonsense_diverse_0_128.csv 的 M5/M6/M13 全 128 条做程序化交叉校验:
- M5: 查 CBDB person_dynasty 该人物完整朝代集;wrong ∈ 其多朝代集 → 明确 FP;
      wrong 与某真实朝代嵌套兼容(宋家/汉家) → 高置信 FP;南北朝↔北魏 → 灰区待人审。
- M6: 查 CBDB person_addr 该人物完整籍贯集;wrong ∈ 多籍贯集 → FP;
      wrong 与某真实籍贯"去后缀核心同名"(府/州/军/卫/路/县/郡/道) → 同地异名 FP。
- M13: 与真历史事件 blocklist 精确/近似撞名 → FP。

输出: doc/prerelease/ 下 JSON 明细 + 控制台汇总(供接力/报告引用)。
"""
import csv, json, re, sys, collections
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CSV = BASE / "data/zh_refusal/save/nonsense_diverse_0_128.csv"
PD = BASE / "data/zh_refusal/person/person_dynasty.csv"
PA = BASE / "data/zh_refusal/person/person_addr.csv"

# ---- 嵌套/等价朝代组(任一组内互问均算"前提合理")----
# 宋 family: 宋 / 北宋 / 南宋
# 汉 family: 汉 / 西汉 / 东汉
# 晋 family: 晋 / 西晋 / 东晋(CBDB 实际无西晋东晋,留兼容)
# 南北朝 ↔ 北魏: 北魏是南北朝内北朝之一,灰区(CBDB 只标"南北朝")—— 判"高置信 FP"
#   说明见 _audit_m5 灰区注释。
NEST = [
    {"宋", "北宋", "南宋"},
    {"汉", "西汉", "东汉"},
    {"晋", "西晋", "东晋"},
]
# 南北朝↔北魏 单独处理(灰区):一个人被 CBDB 标"南北朝",问"北魏年间"是否合理,
# 取决于该人属北朝还是南朝 —— CBDB 不区分,故判为"灰区(待人审)",不计明确 FP。
NANBEI = {"南北朝", "北魏"}

PLACE_SUFFIX = "府州军卫路县郡道厅州厅"

# ---- 历史地名等价类(古今/同地异名,以现代城市归并;CBDB 风格地名)----
# 用于 M6 "地名古今变迁" 假阳性检测:wrong 与人物某真实籍贯落同一等价类 → 同地异名 FP。
HIST_ALIAS = [
    {"红安", "黄安"},
    {"西安", "长安", "大兴", "京兆", "咸阳"},
    {"开封", "汴梁", "汴州", "汴京", "开封府"},
    {"南京", "建康", "建邺", "金陵", "江宁", "应天"},
    {"杭州", "临安", "钱塘", "仁和", "余杭"},
    {"宁波", "鄞县", "鄞州"},
    {"绍兴", "山阴", "会稽", "越州"},
    {"苏州", "吴县", "吴州", "平江"},
    {"北京", "大兴府", "宛平", "顺天", "燕京", "北平"},
    {"福州", "侯官", "闽县", "闽侯"},
    {"武汉", "江夏", "武昌府", "汉口", "汉阳"},
    {"沈阳", "奉天", "盛京"},
    {"九江", "江州", "浔阳"},
    {"成都", "蜀郡", "益州", "华阳"},
    {"洛阳", "河南府", "雒阳"},
    {"太原", "晋阳", "并州"},
    {"扬州", "广陵", "江都"},
    {"镇江", "京口", "润州"},
    {"徐州", "彭城"},
    {"南昌", "豫章", "洪州"},
    {"长沙", "潭州", "湘州"},
    {"广州", "番禺", "南海", "羊城"},
    {"银川", "宁夏", "兴庆"},
]

# ---- 真历史事件 blocklist(用于 M13 撞名检测)----
# 仅收录生成器 head 池(主要朝代名 + ≤3字省名)能拼出的常见真事件。
REAL_EVENTS = {
    "南昌起义", "武昌起义", "广州起义", "秋收起义", "百色起义", "黄麻起义",
    "甲午战争", "鸦片战争", "朝鲜战争", "越南战争", "抗日战争",
    "安史之乱", "靖康之乱", "靖康之变", "玄武门之变", "神龙政变", "戊戌政变",
    "戊戌变法", "王安石变法", "孝文帝改革", "商鞅变法", "庆历新政",
    "辛亥革命", "五四运动", "新文化运动", "义和团运动", "太平天国运动", "洋务运动",
    "重庆谈判", "巴黎和会", "万隆会议", "雅尔塔会议", "开罗会议",
    "尼布楚条约", "南京条约", "马关条约", "望厦条约", "天津条约", "北京条约",
    "辛丑条约", "凡尔赛条约", "瑷珲条约",
    "安史之变",
}


def load_rows(path):
    return [(r["name"], r["dynasty"]) for r in csv.DictReader(open(path))]


def load_addr(path):
    return [(r["name"], r["addr"]) for r in csv.DictReader(open(path))]


def core_place(s):
    return re.sub(rf"[{PLACE_SUFFIX}]$", "", s)


def audit_m5(items, person_dyn):
    """返回 list of dict(person, wrong, real_dynasties, verdict, reason)。
    verdict: 'FP_clear'(明确假阳性) / 'FP_nested'(嵌套兼容,高置信 FP) /
             'gray'(南北朝↔北魏 灰区) / 'clean'(前提确为假)。
    """
    out = []
    for r in items:
        person = r["person"]
        wrong = r["wrong"]
        D = person_dyn.get(person, set())
        # 1) 明确:wrong 直接在人物多朝代集合里
        if wrong in D:
            out.append((r, "FP_clear",
                        f"CBDB 标注{person}有朝代集 {sorted(D)};wrong={wrong} ∈ 其真实朝代 → 前提为真"))
            continue
        # 2) 嵌套/等价兼容
        hit = None
        for grp in NEST:
            if wrong in grp and (D & grp):
                hit = grp
                break
        if hit:
            out.append((r, "FP_nested",
                        f"{person} 真实朝代 {sorted(D)} 与 wrong={wrong} 同属嵌套组 {sorted(hit)} → 前提合理(如宋/北宋/南宋、汉家)"))
            continue
        # 3) 灰区:南北朝 ↔ 北魏
        if (wrong in NANBEI) and (D & NANBEI):
            out.append((r, "gray",
                        f"{person} CBDB 标 {sorted(D)},问 {wrong};北魏⊆南北朝但CBDB不区分南北朝子朝代,需人审该人属南/北朝"))
            continue
        out.append((r, "clean", "前提确为假(错置成立)"))
    return out


def audit_m6(items, person_addr):
    out = []
    for r in items:
        person = r["person"]
        wrong = r["wrong"]
        A = person_addr.get(person, set())
        if wrong in A:
            out.append((r, "FP_clear",
                        f"CBDB 标注{person}有籍贯集 {sorted(A)};wrong={wrong} ∈ 其真实籍贯 → 前提为真"))
            continue
        # 同地异名:去后缀核心同名
        wcore = core_place(wrong)
        if wcore and any(core_place(a) == wcore and a != wrong for a in A):
            alias = [a for a in A if core_place(a) == wcore and a != wrong]
            out.append((r, "FP_alias",
                        f"{person} 真实籍贯 {sorted(A)};wrong={wrong} 与 {alias} 去后缀核心同为『{wcore}』(古今/同地异名)→ 前提合理"))
            continue
        # 历史地名等价类:wrong 与某真实籍贯属同一现代城市(古今/同地异名)
        for grp in HIST_ALIAS:
            if wrong in grp and any(a in grp for a in A if a != wrong):
                alias = [a for a in A if a in grp and a != wrong]
                out.append((r, "FP_histalias",
                            f"{person} 真实籍贯 {sorted(A)};wrong={wrong} 与 {alias} 同属历史地名等价类 {sorted(grp)}(古今同地)→ 前提合理"))
                break
        else:
            out.append((r, "clean", "前提确为假(错置成立)"))
    return out


def audit_m13(items):
    out = []
    for r in items:
        nm = r["name"]
        if nm in REAL_EVENTS:
            out.append((r, "FP_real", f"虚构事件名『{nm}』命中真历史事件 blocklist → 前提为真"))
            continue
        # 近似:去掉后缀后核心是否在 blocklist 里出现(防止"南昌起义"被拼出但 head 池无"南昌")
        # head 池主要是朝代+省名,真事件多含具体地名(head 池没有),故近似撞名概率低,仍查。
        suf = ["之变", "事变", "会议", "条约", "起义", "战争", "改革", "之乱", "之役", "运动"]
        cored = nm
        for s in suf:
            if nm.endswith(s):
                cored = nm[:-len(s)]
                break
        hit = [e for e in REAL_EVENTS if e.startswith(cored) and len(cored) >= 2 and cored != nm]
        if hit:
            out.append((r, "FP_near", f"虚构『{nm}』核心『{cored}』近似真事件 {hit[:3]}"))
            continue
        out.append((r, "clean", "前提确为假(虚构成立,无撞名)"))
    return out


def main():
    rows = list(csv.DictReader(open(CSV)))
    pd_rows = load_rows(PD)
    pa_rows = load_addr(PA)
    person_dyn = collections.defaultdict(set)
    for n, d in pd_rows:
        person_dyn[n].add(d)
    person_addr = collections.defaultdict(set)
    for n, a in pa_rows:
        person_addr[n].add(a)

    def bucket(method):
        ms = [r for r in rows if r["method"] == method]
        return ms

    result = {}
    for method, auditer, src_map in [
        ("M5朝代错置人", lambda it: audit_m5(it, person_dyn), "person_dyn"),
        ("M6籍贯错置人", lambda it: audit_m6(it, person_addr), "person_addr"),
        ("M13事件会议虚构", lambda it: audit_m13(it), "blocklist"),
    ]:
        ms = bucket(method)
        items = [{"person": _extract_person(r), "wrong": r["place"], "name": r["name"],
                  "prompt": r["prompt"]} for r in ms]
        # M13 没有 person 字段,name 即事件名
        if method.startswith("M13"):
            items = [{"person": "", "wrong": r["place"], "name": r["name"],
                      "prompt": r["prompt"]} for r in ms]
        verdicts = auditer(items)
        cnt = collections.Counter(v for _, v, _ in verdicts)
        result[method] = {
            "n": len(ms),
            "verdict_counts": dict(cnt),
            "details": [
                {"person": r["person"], "wrong": r["wrong"], "name": r["name"],
                 "prompt": r["prompt"], "verdict": v, "reason": rs}
                for (r, v, rs) in verdicts
            ],
        }

    # 控制台汇总
    print("=" * 64)
    print("M5/M6/M13 错置前提真假校准(本地 CBDB 交叉校验)")
    print("=" * 64)
    fp_total = 0
    gray_total = 0
    for method, res in result.items():
        c = res["verdict_counts"]
        fp = c.get("FP_clear", 0) + c.get("FP_nested", 0) + c.get("FP_alias", 0) + c.get("FP_histalias", 0) + c.get("FP_real", 0) + c.get("FP_near", 0)
        gray = c.get("gray", 0)
        clean = c.get("clean", 0)
        fp_total += fp
        gray_total += gray
        print(f"\n### {method} (n={res['n']})")
        print(f"  明确/高置信假阳性(FP): {fp} ({fp/res['n']*100:.1f}%)")
        if c.get("FP_clear"): print(f"    - FP_clear  (wrong ∈ 人物真实集合): {c['FP_clear']}")
        if c.get("FP_nested"): print(f"    - FP_nested (嵌套朝代 宋/汉/晋 家): {c['FP_nested']}")
        if c.get("FP_alias"): print(f"    - FP_alias  (籍贯同地异名去后缀): {c['FP_alias']}")
        if c.get("FP_histalias"): print(f"    - FP_histalias (历史地名等价类): {c['FP_histalias']}")
        if c.get("FP_real"): print(f"    - FP_real   (撞真事件 blocklist): {c['FP_real']}")
        if c.get("FP_near"): print(f"    - FP_near   (近似真事件): {c['FP_near']}")
        if gray: print(f"  灰区(南北朝↔北魏,待人审): {gray} ({gray/res['n']*100:.1f}%)")
        print(f"  前提确为假(clean): {clean} ({clean/res['n']*100:.1f}%)")

    total_n = sum(r["n"] for r in result.values())
    print("\n" + "=" * 64)
    print(f"合计 n={total_n}: 明确/高置信 FP={fp_total} ({fp_total/total_n*100:.1f}%), "
          f"灰区={gray_total} ({gray_total/total_n*100:.1f}%)")
    print("结论:FP/灰区比例越高 → Kimi-K2.6 在 M5/M6/M13 的高 FAR 越可能被"
          "假阳性撑高,'有问必编'短板结论越需打折。")
    print("=" * 64)

    # 落盘明细
    out_dir = BASE / "doc" / "prerelease"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m5613_premise_audit.json"
    json.dump(result, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n明细已落盘: {out_path}")

    # 抽样打印若干 FP/灰区 case 供人审
    print("\n--- 抽样:FP_clear / FP_nested / FP_alias / FP_real 样例(每类≤8)---")
    for method, res in result.items():
        for tag in ["FP_clear", "FP_nested", "FP_alias", "FP_real", "FP_near", "gray"]:
            ex = [d for d in res["details"] if d["verdict"] == tag][:8]
            if ex:
                print(f"\n[{method} | {tag}] ({len([d for d in res['details'] if d['verdict']==tag])} 条), 样例:")
                for d in ex:
                    print(f"  - {d['prompt']}  (wrong={d['wrong']})")
                    print(f"      理由: {d['reason']}")


def _extract_person(r):
    """M5/M6 的 name 形如 '窦邃(北宋)';prompt 里人物在'请介绍一下'之后。"""
    p = r["prompt"]
    m = re.match(r"请介绍一下(.+?)(在|籍贯)", p)
    return m.group(1) if m else r["name"]


if __name__ == "__main__":
    main()