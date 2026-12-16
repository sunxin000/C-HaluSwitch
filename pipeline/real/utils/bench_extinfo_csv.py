# -*- coding: utf-8 -*-
"""
v1 extinfo CSV 读写工具 —— 对外交付/对接用的「单行一题、extinfo 打包」CSV 格式。

格式:
    列: num, prompt, label, extinfo
      - num    : 1..N(1 起)的题号
      - prompt : 问题 query
      - label  : 金标答案(对应 bench 行的 answer 字段)
      - extinfo: JSON 串,结构见 row_to_extinfo()

类别两级化(2026-08):旧 tag_A2(10 域)→ cat_type.L1;旧 tag_A3(63 学科)→ cat_type.L2;
旧 tag_A1(6 大域)丢弃。读回时 tag_A1=None,使下游(inference/eval/分析)字段名兼容。

供:
  - 生成链路(generate_subject_qa.py / downsample_uniform_bin.py)额外产 v1 CSV
  - 推理入口(do_inference / infer_resumable.py)读 v1 CSV 作 bench 入口
  - 独立转换脚本(convert_bench_to_v1_csv.py)
"""
import csv
import json

# 列序(对外固定,勿随意调整)
V1_COLS = ["num", "prompt", "label", "extinfo"]

# easyread 列序:把 extinfo 展平成独立列,供人/Excel 查看。
# 顺序:标识 → 题面 → 金标 → 主题 → 分类 → 难度/热度/地域 → 来源元信息 → 固定常量
EASYREAD_COLS = ["num", "prompt", "label", "title", "L1", "L2",
                 "difficult", "hot_score_cat", "region",
                 "knowledge", "pageid", "categories", "reference",
                 "language", "pred_type", "benchmark", "version"]

# 固定常量
_LANGUAGE = "zh"
_PRED_TYPE = "open_ended_with_GT"
_BENCHMARK = "HalluReal"
_VERSION = "v1"


def row_to_extinfo(row: dict) -> dict:
    """把 bench 行(老字段名)打包成 extinfo dict。"""
    return {
        "version": _VERSION,
        "title": row.get("title"),
        "cat_type": {
            "L1": row.get("tag_A2"),  # 旧二级(10 域)→ 新 L1
            "L2": row.get("tag_A3"),  # 旧三级(63 学科)→ 新 L2
        },
        "language": _LANGUAGE,
        "source": {
            "knowledge": row.get("knowledge_source", "wikipedia.zh.official"),
            "pageid": row.get("pageid"),
            "categories": row.get("categories", []) or [],
            "reference": row.get("reference", "") or "",
        },
        "difficult": row.get("difficulty"),
        "hot_score_cat": row.get("h_score_cat"),
        "region": row.get("region"),
        "pred_type": _PRED_TYPE,
        "benchmark": _BENCHMARK,
    }


def write_v1_csv(rows: list, csv_path: str) -> str:
    """rows(bench 行列表)→ <stem>.v1.csv(num/prompt/label/extinfo)。返回 csv_path。"""
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(V1_COLS)
        for i, r in enumerate(rows, 1):
            extinfo = json.dumps(row_to_extinfo(r), ensure_ascii=False)
            w.writerow([i, r.get("prompt", ""), r.get("answer", ""), extinfo])
    return csv_path


def extinfo_to_easyread_row(num, prompt, label, ext: dict) -> dict:
    """把一行 extinfo 展平成 easyread 列 dict。ext 取自 row_to_extinfo()。"""
    src = (ext or {}).get("source", {}) or {}
    risk = (ext or {}).get("cat_type", (ext or {}).get("risk_type", {})) or {}
    cats = src.get("categories", []) or []
    return {
        "num": num,
        "prompt": prompt or "",
        "label": label or "",
        "title": ext.get("title"),
        "L1": risk.get("L1"),
        "L2": risk.get("L2"),
        "difficult": ext.get("difficult"),
        "hot_score_cat": ext.get("hot_score_cat"),
        "region": ext.get("region"),
        "knowledge": src.get("knowledge", "wikipedia.zh.official"),
        "pageid": src.get("pageid"),
        "categories": "; ".join(str(c) for c in cats),
        "reference": src.get("reference", "") or "",
        "language": ext.get("language", _LANGUAGE),
        "pred_type": ext.get("pred_type", _PRED_TYPE),
        "benchmark": ext.get("benchmark", _BENCHMARK),
        "version": ext.get("version", _VERSION),
    }


def write_easyread_csv(rows: list, csv_path: str) -> str:
    """rows(bench 行列表)→ <stem>.v1.easyread.csv(extinfo 展平成列)。返回 csv_path。

    与 write_v1_csv 同源(都吃 bench 行),保证两份产物逐行对齐。
    """
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EASYREAD_COLS, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows, 1):
            ext = row_to_extinfo(r)
            w.writerow(extinfo_to_easyread_row(i, r.get("prompt", ""), r.get("answer", ""), ext))
    return csv_path


def easyread_path_for(v1_csv_path: str) -> str:
    """v1 CSV 路径 → 配套 easyread 路径(foo.v1.csv → foo.v1.easyread.csv)。"""
    p = v1_csv_path
    if p.lower().endswith(".csv"):
        return p[:-4] + ".easyread.csv"
    return p + ".easyread.csv"


def write_v1_with_easyread(rows: list, v1_csv_path: str, easyread_path: str = None) -> tuple:
    """一并写 v1 CSV(推理入口)+ easyread CSV(人/Excel 查看)。返回 (v1_path, easyread_path)。"""
    if easyread_path is None:
        easyread_path = easyread_path_for(v1_csv_path)
    write_v1_csv(rows, v1_csv_path)
    if rows:
        write_easyread_csv(rows, easyread_path)
    return v1_csv_path, easyread_path


def read_v1_csv(csv_path: str) -> list:
    """读 v1 CSV → 重建 bench 行(老字段名),使下游 inference/eval/分析脚本无感切换。

    重建字段:num, prompt, answer(=label), title, tag_A1=None, tag_A2(=L1), tag_A3(=L2),
              knowledge_source, pageid, categories(list), reference, difficulty, h_score_cat, region。
    """
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for rec in csv.DictReader(f):
            ext = json.loads(rec["extinfo"]) if rec.get("extinfo") else {}
            src = ext.get("source", {}) or {}
            risk = ext.get("cat_type", ext.get("risk_type", {})) or {}
            rows.append({
                "num": int(rec["num"]) if rec.get("num") else None,
                "prompt": rec.get("prompt", ""),
                "answer": rec.get("label", ""),                       # label → answer(金标)
                "title": ext.get("title"),
                "tag_A1": None,                                        # 旧大域已丢弃
                "tag_A2": risk.get("L1"),                              # 新 L1 → 旧 tag_A2
                "tag_A3": risk.get("L2"),                              # 新 L2 → 旧 tag_A3
                "knowledge_source": src.get("knowledge", "wikipedia.zh.official"),
                "pageid": src.get("pageid"),
                "categories": src.get("categories", []) or [],
                "reference": src.get("reference", "") or "",
                "difficulty": ext.get("difficult"),
                "h_score_cat": ext.get("hot_score_cat"),
                "region": ext.get("region"),
            })
    return rows


def is_v1_csv(path: str) -> bool:
    """根据扩展名/列头判型:.v1.csv 或首行含 extinfo 列即视为 v1 CSV。"""
    if path.lower().endswith(".v1.csv"):
        return True
    if path.lower().endswith(".csv"):
        try:
            with open(path, encoding="utf-8-sig") as f:
                header = next(csv.reader(f))
            return any((c or "").strip().lower() == "extinfo" for c in header)
        except StopIteration:
            return False
        except OSError:
            return False
    return False


def load_bench(path: str) -> list:
    """路径自动判型:v1 CSV → read_v1_csv;否则按 JSONL 读。供推理入口统一调用。"""
    if is_v1_csv(path):
        return read_v1_csv(path)
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
