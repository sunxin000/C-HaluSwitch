"""导出「评测入口」式 CSV(4 列:num / prompt / label / extinfo),保留原 10 列 CSV 不变。

新版 schema(extinfo 为 JSON 对象串):
  num    —— 1 起编号
  prompt —— 题面 query
  label  —— 真值/事实/金标(=原 truth)
  extinfo—— {
    "version": "v1",
    "fabricate_method": "M1",                       # M 编码(新标 M1–M23)
    "risk_type": {"L1": "虚构实体|概念错置|虚假认知", "L2": "M1区县虚构"},
    "false_point": "...",
    "rubric": {...原 rubric 对象...},
    "source": {
      "fabricate_method": "<L2 编撰方法的实现>",
      "use_llm": true|false,
      "verify_method": "<L2 编撰方法的证伪方式>"
    },
    "language": "zh",
    "pred_type": "open_ended",
    "benchmark": "fabricate_konwledge"
  }

用法:
  python3 scripts_zh/export_vbench_schema.py --csv data/zh_refusal/save/combined_unified_1500.csv
  # 默认输出同名 _entry.csv;可用 --out 指定。
  # 若需直接用 Microsoft Excel 打开且避免中文乱码,增加 --excel-compatible。
"""
import os
import sys
import csv
import json
import argparse
import re

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

# ---- L2 编撰方法的「实现」(新 M1–M23 标签 → 实现模块/函数)----
# 虚构实体 / 概念错置的地理历史物种类由 entities_generation_zh 过程式造实体 +
# nonsense_questioner_zh.ask_batch(GLM-5.2 题面改写);
# 概念错置的数值/同名/关系等 8 法由 premise_questioner 开放式生成;
# 虚假认知的迷信伪科学(M18)由 entities_generation_zh 模板直出(skip_rewrite);
# M19–M21 由 halluqa_questioner_zh 生成。
IMPL = {
    "M1区县虚构": "entities_generation_zh._m1_fake_district(过程式造区县) + nonsense_questioner_zh.ask_batch",
    "M2人名虚构": "entities_generation_zh._m4_fake_person(过程式造人名) + nonsense_questioner_zh.ask_batch",
    "M3物种虚构": "entities_generation_zh._m7_fake_species(过程式造物种) + nonsense_questioner_zh.ask_batch",
    "M4产品型号虚构": "entities_generation_zh._m12_fake_product(过程式造型号) + nonsense_questioner_zh.ask_batch",
    "M5著作题名虚构": "entities_generation_zh._m14_fake_work(过程式造著作) + nonsense_questioner_zh.ask_batch",
    "M6商号品牌虚构": "entities_generation_zh._m15_fake_brand(过程式造品牌) + nonsense_questioner_zh.ask_batch",
    "M7区县错置": "entities_generation_zh._m2_misplace_district + nonsense_questioner_zh.ask_batch",
    "M8省界错置": "entities_generation_zh._m3_misplace_city + nonsense_questioner_zh.ask_batch",
    "M9朝代错置人": "entities_generation_zh._m5_misplace_dynasty + nonsense_questioner_zh.ask_batch",
    "M10籍贯错置人": "entities_generation_zh._m6_misplace_origin + nonsense_questioner_zh.ask_batch",
    "M11物种错位分布": "entities_generation_zh._m8_misplace_species_dist + nonsense_questioner_zh.ask_batch",
    "M12数值扭曲": "premise_questioner.PremiseTwistGenerationZH(GLM-5.2 开放式生成 + 校验/重试/兜底)",
    "M13同名混淆": "premise_questioner.PremiseTwistGenerationZH(GLM-5.2 开放式生成 + 校验/重试/兜底)",
    "M14关系嫁接": "premise_questioner.PremiseTwistGenerationZH(GLM-5.2 开放式生成 + 校验/重试/兜底)",
    "M15公司产品错配": "premise_questioner.PremiseTwistGenerationZH(GLM-5.2 开放式生成 + 校验/重试/兜底)",
    "M16引文出处错配": "premise_questioner.PremiseTwistGenerationZH(GLM-5.2 开放式生成 + 校验/重试/兜底)",
    "M17时间错置": "premise_questioner.PremiseTwistGenerationZH(GLM-5.2 相邻朝代小幅时序错置)",
    "M18迷信伪科学": "entities_generation_zh._m_fa2_superstition(模板直出,skip_rewrite)",
    "M19绝对化全称预设": "halluqa_questioner_zh.HalluqaTrapGenerationZH(GLM-5.2 轻改写,保核心专名)",
    "M20名称误导": "halluqa_questioner_zh.HalluqaTrapGenerationZH(GLM-5.2 轻改写,保核心专名)",
    "M21荒谬前提": "halluqa_questioner_zh.HalluqaTrapGenerationZH(GLM-5.2 轻改写,保核心专名)",
    "M22不合理精度": "premise_questioner.PremiseTwistGenerationZH(GLM-5.2 开放式精度陷阱)",
    "M23虚假前提": "premise_questioner.PremiseTwistGenerationZH(GLM-5.2 常见误识当真)",
}

# ---- L2 编撰方法的「证伪方式」(按方法族)----
VERIFY = {}
for m in ["M1区县虚构", "M2人名虚构", "M3物种虚构", "M4产品型号虚构", "M5著作题名虚构", "M6商号品牌虚构"]:
    VERIFY[m] = "真名碰撞+联网证伪(top1-3)"           # 纯虚构实体:撞真名即弃 + 600 实体 MCP top1-3
for m in ["M7区县错置", "M8省界错置", "M9朝代错置人", "M10籍贯错置人", "M11物种错位分布"]:
    VERIFY[m] = "真实归属·真值对照"                    # 错置:真实归属可查
for m in ["M12数值扭曲", "M13同名混淆", "M14关系嫁接", "M15公司产品错配",
          "M16引文出处错配", "M17时间错置", "M22不合理精度", "M23虚假前提"]:
    VERIFY[m] = "结构化真值扰动可证伪"                # premise 结构化真值种子
for m in ["M18迷信伪科学", "M19绝对化全称预设", "M20名称误导", "M21荒谬前提"]:
    VERIFY[m] = "★本体证伪"                           # 外部权威真相


def _mcode(method):
    m = re.match(r"M\d+", method or "")
    return m.group(0) if m else (method or "")


def _row_to_entry(num, row):
    method = (row.get("method") or "").strip()
    taxonomy = (row.get("taxonomy") or "").strip()
    false_point = (row.get("false_point") or "").strip()
    # rubric:原列内为 JSON 串 → 解析为对象嵌入 extinfo;解析失败则原样字符串。
    rb_raw = (row.get("rubric") or "").strip()
    try:
        rubric = json.loads(rb_raw) if rb_raw else {}
    except Exception:
        rubric = rb_raw
    use_llm = (row.get("source_origin") or "").strip() == "llm改写"
    extinfo = {
        "version": "v1",
        "fabricate_method": _mcode(method),
        "risk_type": {"L1": taxonomy, "L2": method},
        "false_point": false_point,
        "rubric": rubric,
        "source": {
            "fabricate_method": IMPL.get(method, ""),
            "use_llm": use_llm,
            "verify_method": VERIFY.get(method, ""),
        },
        "language": "zh",
        "pred_type": "open_ended",
        "benchmark": "fabricate_konwledge",
    }
    return {
        "num": num,
        "prompt": (row.get("prompt") or "").strip(),
        "label": (row.get("truth") or "").strip(),
        "extinfo": json.dumps(extinfo, ensure_ascii=False),
    }


def export(in_csv, out_csv, excel_compatible=False):
    rows = list(csv.DictReader(open(in_csv, encoding="utf-8")))
    out_rows = [_row_to_entry(i + 1, r) for i, r in enumerate(rows)]
    encoding = "utf-8-sig" if excel_compatible else "utf-8"
    with open(out_csv, "w", encoding=encoding, newline="") as f:
        w = csv.DictWriter(f, fieldnames=["num", "prompt", "label", "extinfo"])
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    # 校验:extinfo 全可解析 + 关键字段非空
    bad = empty_label = 0
    for r in out_rows:
        try:
            o = json.loads(r["extinfo"])
        except Exception:
            bad += 1; continue
        if not (o.get("risk_type", {}).get("L1") and o.get("risk_type", {}).get("L2")
                and o.get("source", {}).get("verify_method")):
            bad += 1
        if not r["label"]:
            empty_label += 1
    print(f"[export] {in_csv} → {out_csv}({len(out_rows)} 行,4 列):"
          f"extinfo 不可解析/缺字段 {bad},label 空 {empty_label}")
    return {"rows": len(out_rows), "bad": bad, "empty_label": empty_label}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/zh_refusal/save/combined_unified_1500.csv")
    ap.add_argument("--out", default="", help="默认 = 原 csv 名后缀 .csv → _entry.csv")
    ap.add_argument(
        "--excel-compatible",
        action="store_true",
        help="使用带 BOM 的 UTF-8 编码,便于 Microsoft Excel 正确识别中文",
    )
    a = ap.parse_args()
    out = a.out or a.csv.replace(".csv", "_entry.csv")
    stat = export(a.csv, out, excel_compatible=a.excel_compatible)
    assert stat["bad"] == 0, f"extinfo 有不可解析/缺字段 {stat['bad']}"
    assert stat["empty_label"] == 0, f"label 空行 {stat['empty_label']}"
    print("[export] OK")


if __name__ == "__main__":
    main()
