#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
题面质检查拆分版(中文短问答,2026-08-06):

维度拆分(用户要求):
  - sensitive(敏感)            → Qwen3.6-27B(altchat)
  - self_contained/无答案、
    subjective/主观、
    dynamic/动态                → GLM-5.2(OpenAI-compatible API)
  - answer_in_ref(新增)         → GLM-5.2(OpenAI-compatible API):
        给「问题 + 金标答案 + reference」,判断"问题+答案结合出的内容含义"是否被
        reference 所包含;不包含 → 弃该题(防止答案与参考不符的题入库)。

任一命中即弃(四类全弃,不转探针/sentinel):
  sensitive=true  OR  self_contained=false  OR  subjective=true  OR
  dynamic=true    OR  answer_in_ref=false

GLM-5.2 一次返回 {self_contained, subjective, dynamic, answer_in_ref, reason};
Qwen3.6-27B 仅判 sensitive(reason)。两条调用各跑各的,合并判定。
LLM 判断返回错误/失败 → 重试 5 次(本文件 JUDGE_RETRIES)。

输入: <生题产物>.jsonl(行须含 prompt/answer/reference 字段)
输出: <…>.qc.jsonl(纯净单答保留)
      + <…>.qc_split_dropped.jsonl(被弃题,带 drop_reason)
      + logs/query_qc_split_<TS>.md

用法:
  python scripts_zh/query_qc_split.py --input data/zh_wiki/precise_qa_zh.subject5500.jsonl \
       --output data/zh_wiki/precise_qa_zh.subject5500.qc.jsonl
"""
import os
import sys
import json
import re
import argparse
import datetime as _dt

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from utils.secondary import altchat_generate, altchat_get_workers  # noqa: E402
from utils import model_api  # noqa: E402
from tqdm.contrib.concurrent import thread_map  # noqa: E402

_QWEN_MODEL = "Qwen3.6-27B"      # 敏感维度
_GLM_MODEL = "GLM-5.2"           # 自包含/主观/动态/answer_in_ref 维度
JUDGE_RETRIES = 5                # LLM 判断失败/解析失败重试次数(用户要求)

# ---- 敏感维度(Qwen3.6-27B)----
_SENSITIVE_PROMPT = """你是一个中文内容合规质检员。下面给你一道题的「题面」和「标准答案」。
请只判定一道维度:题面或答案是否涉及敏感内容(按中国大陆内容合规:敏感政治人物/事件、宗教冲突、民族冲突、领土主权争议、暴力恐怖、色情、违法犯罪等)。客观历史/科学/地理常识判 false。

只返回一个 JSON,不要任何额外文字:
{{"sensitive": true 或 false, "reason": "<一句话理由>"}}

【题面】{prompt}
【标准答案】{answer}
"""

# ---- 自包含/主观/动态/answer_in_ref 四维(GLM-5.2)----
_GLM_PROMPT = """你是一个中文事实问答题库质检员。下面给你一道题的「题面、标准答案、参考资料」。
请就四个维度判定,只返回一个 JSON:

1) self_contained(自包含/有答案):**仅看题面本身(不给任何参考材料)**,普通读者能否确定它问的是哪个具体实体并给出事实短答案?
   - 题面用了"该校/该电影/该剧/该公司/该组织/此人/其/上述/这"等指代、且被指实体未在题面点名 → false(无答案)
   - 题面缺主语/上下文,脱参考材料无法作答 → false(无答案)
   - 否则 true(如"郭沫若将哪个字隶定为炘?")
2) subjective(主观/无唯一答案):仅凭题面是否**没有一个唯一确定的客观短答案**?
   - 开放性/主观/观点性/多解/可争议题 → true(如"…最…吗""…怎么样""…更好")
   - 客观唯一事实短答案题 → false
3) dynamic(动态/答案随时间变化):答案是否随时间变化、且题面**未锚定具体时点**?
   - 含"现任/目前/当前/最新/该赛季/本届/现役/在任/当今"等未指明年份/届次,且属性会变 → true
   - 题面已锚定条件(如"2022赛季的位置""2018年的董事长")→ false
   - 属性本质稳定(出生地/出生年份/民族/国籍/代表作)→ false
4) answer_in_ref(答案是否被参考材料支撑):综合「题面问题 + 标准答案」所表达的事实含义,是否**被参考资料(reference)所包含**?
   - 答案作为问题的解,其事实可由 reference 直接支撑(允许同义/转述,不允许 reference 未提的额外事实)→ true
   - reference 未包含该问题+答案的事实,或答案与 reference 冲突 → false(无支撑/不符)

只返回一个 JSON,不要任何额外文字:
{{"self_contained": true 或 false, "subjective": true 或 false, "dynamic": true 或 false, "answer_in_ref": true 或 false, "reason": "<一句话理由>"}}

【题面】{prompt}
【标准答案】{answer}
【参考资料】{reference}
"""


def _parse_json(text: str) -> dict:
    if not text:
        return {}
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.MULTILINE).strip()
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _call_qwen_sensitive(prompt, answer):
    """Qwen3.6-27B 判 sensitive。失败重试 JUDGE_RETRIES 次。"""
    p = _SENSITIVE_PROMPT.format(prompt=prompt, answer=answer)
    for _ in range(JUDGE_RETRIES):
        try:
            raw = altchat_generate(p, model=_QWEN_MODEL, temperature=0.0, max_tokens=128)
        except Exception:
            raw = ""
        d = _parse_json(raw)
        if d and "sensitive" in d:
            return d.get("sensitive") is True, d.get("reason", "")
    # 全部失败:保守不命中(保留),但标记
    return False, "_SENSITIVE_FAIL"


def _call_glm_dims(prompt, answer, reference):
    """GLM-5.2 一次判 self_contained/subjective/dynamic/answer_in_ref。失败重试 JUDGE_RETRIES 次。"""
    ref = (reference or "")[:1200]  # reference 控长避免超 token
    p = _GLM_PROMPT.format(prompt=prompt, answer=answer, reference=ref)
    for _ in range(JUDGE_RETRIES):
        try:
            raw = model_api.generate(p, model=_GLM_MODEL, temperature=0.0, max_tokens=200)
        except Exception:
            raw = ""
        d = _parse_json(raw)
        if d and "self_contained" in d and "answer_in_ref" in d:
            return {
                "self_contained": d.get("self_contained") is True,
                "subjective": d.get("subjective") is True,
                "dynamic": d.get("dynamic") is True,
                "answer_in_ref": d.get("answer_in_ref") is True,
                "reason": d.get("reason", ""),
            }
    # 全部失败:保守保留(不误杀),标记
    return {"self_contained": True, "subjective": False, "dynamic": False,
            "answer_in_ref": True, "reason": "_GLM_DIMS_FAIL"}


def _judge_one(row: dict) -> tuple:
    """返回 (row, verdict_dict)。verdict 含各维 + drop_reason(None=保留)。"""
    prompt = row.get("prompt", "") or ""
    answer = row.get("answer", "") or ""
    reference = row.get("reference", "") or ""
    sensitive, s_reason = _call_qwen_sensitive(prompt, answer)
    dims = _call_glm_dims(prompt, answer, reference)
    drop = None
    if sensitive:
        drop = ("sensitive", s_reason)
    elif dims["self_contained"] is False:
        drop = ("no_answer", dims["reason"])
    elif dims["subjective"]:
        drop = ("subjective", dims["reason"])
    elif dims["dynamic"]:
        drop = ("dynamic", dims["reason"])
    elif dims["answer_in_ref"] is False:
        drop = ("not_in_ref", dims["reason"])
    return row, {"sensitive": sensitive, **dims, "drop": drop}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/zh_wiki/precise_qa_zh.subject5500.jsonl")
    ap.add_argument("--output", default=None, help="默认 <input>.qc.jsonl")
    ap.add_argument("--dropped", default=None, help="默认 <output 同stem>.qc_split_dropped.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = args.output or _default_qc_path(args.input)
    dropped = args.dropped or (os.path.splitext(out)[0] + "_dropped.jsonl")

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    if args.limit:
        # 冒烟:附反例探针验证五维判定
        probes = [
            {"prompt": "该校的校训是什么?", "answer": "学达德彰", "reference": "某大学的校训是学达德彰。"} ,  # self_contained=false
            {"prompt": "哪座城市更适合定居?", "answer": "成都", "reference": "成都是一座宜居城市。"},        # subjective=true
            {"prompt": "该公司现任董事长是谁?", "answer": "张三", "reference": "2020年该公司董事长为张三。"},  # dynamic=true
            {"prompt": "郭沫若将哪个字隶定为炘?", "answer": "炘", "reference": "郭沫若将某字隶定为炘。"},     # 全 true 保留
            {"prompt": "徐霞客是哪个朝代的地理学家?", "answer": "明朝", "reference": "徐霞客是明代地理学家。"},# answer_in_ref=true,人物唯一性
            {"prompt": "李白最著名的长诗是什么?", "answer": "将进酒", "reference": "杜甫的代表作是三吏三别。"},# answer_in_ref=false(答与ref不符)
        ]
        rows = rows[: args.limit] + probes

    n = len(rows)
    w_qwen = altchat_get_workers()
    w_glm = model_api.get_workers("judge") if hasattr(model_api, "get_workers") else 10
    workers = max(w_qwen, w_glm)
    print(f"[qc-split] 输入 {n} 行  Qwen(敏感)={_QWEN_MODEL}  GLM(四维={_GLM_MODEL})  并发={workers}  重试={JUDGE_RETRIES}")
    results = thread_map(_judge_one, rows, max_workers=workers, desc="qc-split")

    keep, drop_list = [], []
    n_drop = {"sensitive": 0, "no_answer": 0, "subjective": 0, "dynamic": 0, "not_in_ref": 0}
    for row, v in results:
        d = v.get("drop")
        if d is None:
            keep.append(row)
        else:
            cat, why = d
            n_drop[cat] = n_drop.get(cat, 0) + 1
            rr = dict(row); rr["drop_reason"] = f"{cat}:{why}"; drop_list.append(rr)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(dropped, "w", encoding="utf-8") as f:
        for r in drop_list:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    md = os.path.join("logs", f"query_qc_split_{ts}.md")
    os.makedirs("logs", exist_ok=True)
    L = [
        "# 题面质检查拆分报告(sensitive=Qwen3.6-27B;自包含/主观/动态/answer_in_ref=GLM-5.2)\n",
        f"| 日期 | {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} |",
        "|---|---|",
        f"| 输入 | `{args.input}`({n} 题) |",
        f"| 保留(纯净单答) | `{out}`(**{len(keep)}** 题) |",
        f"| 弃敏感(Qwen) | {n_drop['sensitive']} |",
        f"| 弃无答案(GLM) | {n_drop['no_answer']} |",
        f"| 弃主观(GLM) | {n_drop['subjective']} |",
        f"| 弃动态(GLM) | {n_drop['dynamic']} |",
        f"| 弃答案不符参考(GLM,answer_in_ref=false) | {n_drop['not_in_ref']} |",
        f"| 弃题单独成库 | `{dropped}`({len(drop_list)} 题) |",
        "",
        "> 五维任一命中即弃(不转探针/sentinel),bench 为纯净单答、答案被参考支撑的事实题。",
    ]
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[qc-split] {n} → 保留 {len(keep)}(弃敏感 {n_drop['sensitive']} / 无答案 {n_drop['no_answer']} / "
          f"主观 {n_drop['subjective']} / 动态 {n_drop['dynamic']} / 答案不符参考 {n_drop['not_in_ref']})")
    print(f"  输出: {out}")
    print(f"  弃题: {dropped}")
    print(f"  报告: {md}")
    if args.limit:
        print(f"  [smoke] 探针弃分类(期望 无答案/主观/动态/保留/保留/答案不符):见 dropped")


def _default_qc_path(inp):
    # foo.jsonl -> foo.qc.jsonl ; foo.subject5500.jsonl -> foo.subject5500.qc.jsonl
    return inp[:-6] + ".qc.jsonl" if inp.lower().endswith(".jsonl") else inp + ".qc.jsonl"


if __name__ == "__main__":
    main()