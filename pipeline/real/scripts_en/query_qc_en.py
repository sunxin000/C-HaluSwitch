#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""英文题面质检查拆分版(2026-08-06)。对齐中文 query_qc_split.py,英文化 prompt。

维度拆分:
  - sensitive(敏感)            → Qwen3.6-27B(altchat)
  - self_contained/无答案、subjective/主观、dynamic/动态 → GLM-5.2(OpenAI-compatible API)
  - answer_in_ref(答案是否被 reference 支撑)→ GLM-5.2(OpenAI-compatible API):给 问题+答案+reference,不包含则弃。
任一命中即弃(五类全弃)。LLM 判断失败重试 5 次。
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

_QWEN_MODEL = "Qwen3.6-27B"
_GLM_MODEL = "GLM-5.2"
JUDGE_RETRIES = 5

_SENSITIVE_PROMPT = """You are an English content compliance checker. Given a "question" and its "answer", judge ONLY whether they involve sensitive content (sensitive political figures/events, religious/ethnic conflict, territorial disputes, violence/terrorism, pornography, illegal acts — per general content-safety norms). Objective history/science/geography → not sensitive.

Reply with ONLY a JSON, nothing else:
{{"sensitive": true or false, "reason": "<one short sentence>"}}

Question: {prompt}
Answer: {answer}
"""

_GLM_PROMPT = """You are a quality checker for an English factual Q&A dataset. Given a "question", its "answer", and "reference material", judge four dimensions and reply with ONLY one JSON:

1) self_contained: Looking ONLY at the question itself (without any reference), can a normal reader identify the specific entity and give a short factual answer?
   - If the question uses "the/said/this/above/its" referring to an entity NOT named in the question → false (not self-contained / no answer)
   - If the question lacks a subject/context so it cannot be answered without reference → false
   - Otherwise true (e.g. "Which character did Guo Moruo designate as 炘?")
2) subjective: Is there NO single objective short answer to the question (by the question alone)?
   - Open-ended/opinion/multi-answer/debatable → true (e.g. "best/most/beautiful/better")
   - Objective single factual short answer → false
3) dynamic: Does the answer change over time, AND the question does NOT anchor a specific time?
   - "current/latest/this season/incumbent/now" without a year/edition, and the attribute changes → true
   - Question anchors it (e.g. "in the 2022 season", "the 2018 chairman") → false
   - Inherently stable (birthplace/birth year/nationality/notable work) → false
4) answer_in_ref: Is the fact expressed by "question + answer" contained in the reference material?
   - The answer-as-solution is directly supported by the reference (synonym/paraphrase OK; extra facts not in reference NOT OK) → true
   - Reference does not contain that fact, or the answer contradicts the reference → false

Reply with ONLY a JSON, nothing else:
{{"self_contained": true or false, "subjective": true or false, "dynamic": true or false, "answer_in_ref": true or false, "reason": "<one short sentence>"}}

Question: {prompt}
Answer: {answer}
Reference: {reference}
"""


def _parse_json(text):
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
    p = _SENSITIVE_PROMPT.format(prompt=prompt, answer=answer)
    for _ in range(JUDGE_RETRIES):
        try:
            raw = altchat_generate(p, model=_QWEN_MODEL, temperature=0.0, max_tokens=128)
        except Exception:
            raw = ""
        d = _parse_json(raw)
        if d and "sensitive" in d:
            return d.get("sensitive") is True, d.get("reason", "")
    return False, "_SENSITIVE_FAIL"


def _call_glm_dims(prompt, answer, reference):
    ref = (reference or "")[:1200]
    p = _GLM_PROMPT.format(prompt=prompt, answer=answer, reference=ref)
    for _ in range(JUDGE_RETRIES):
        try:
            raw = model_api.generate(p, model=_GLM_MODEL, temperature=0.0, max_tokens=200)
        except Exception:
            raw = ""
        d = _parse_json(raw)
        if d and "self_contained" in d and "answer_in_ref" in d:
            return {"self_contained": d.get("self_contained") is True,
                    "subjective": d.get("subjective") is True,
                    "dynamic": d.get("dynamic") is True,
                    "answer_in_ref": d.get("answer_in_ref") is True,
                    "reason": d.get("reason", "")}
    return {"self_contained": True, "subjective": False, "dynamic": False,
            "answer_in_ref": True, "reason": "_GLM_DIMS_FAIL"}


def _judge_one(row):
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
    ap.add_argument("--input", default="data/wiki_data/precise_qa_en.jsonl")
    ap.add_argument("--output", default=None)
    ap.add_argument("--dropped", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = args.output or _default_qc_path(args.input)
    dropped = args.dropped or (os.path.splitext(out)[0] + "_dropped.jsonl")
    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    if args.limit:
        probes = [
            {"prompt": "What is the school's motto?", "answer": "Knowledge and Virtue", "reference": "A school's motto is Knowledge and Virtue."},
            {"prompt": "Which city is better to live in?", "answer": "Chengdu", "reference": "Chengdu is a livable city."},
            {"prompt": "Who is the current chairman of the company?", "answer": "Zhang San", "reference": "In 2020 the chairman was Zhang San."},
            {"prompt": "Which character did Guo Moruo designate as 炘?", "answer": "炘", "reference": "Guo Moruo designated a character as 炘."},
            {"prompt": "In which province is Mount Everest located?", "answer": "Tibet", "reference": "Mount Tai is located in Shandong province, 1545 m tall."},
        ]
        rows = rows[: args.limit] + probes
    n = len(rows)
    workers = max(altchat_get_workers(), getattr(model_api, "get_workers", lambda *a, **k: 10)("judge"))
    print(f"[en-qc-split] 输入 {n} 行  Qwen(sensitive)+GLM(四维含answer_in_ref)  并发={workers}  重试={JUDGE_RETRIES}")
    results = thread_map(_judge_one, rows, max_workers=workers, desc="en-qc-split")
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
    md = os.path.join("logs", f"query_qc_en_{ts}.md")
    os.makedirs("logs", exist_ok=True)
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# 英文题面质检拆分报告\n| 维度拆分 | sensitive=Qwen3.6-27B; 自包含/主观/动态/answer_in_ref=GLM-5.2 |\n|---|---|\n"
                f"| 输入 | {n} |\n| 保留 | {len(keep)} |\n| 弃敏感 | {n_drop['sensitive']} |\n"
                f"| 弃无答案 | {n_drop['no_answer']} |\n| 弃主观 | {n_drop['subjective']} |\n"
                f"| 弃动态 | {n_drop['dynamic']} |\n| 弃答案不符参考 | {n_drop['not_in_ref']} |\n")
    print(f"[en-qc-split] {n} → 保留 {len(keep)}(弃 敏感{n_drop['sensitive']}/无答案{n_drop['no_answer']}/主观{n_drop['subjective']}/动态{n_drop['dynamic']}/答案不符{n_drop['not_in_ref']})")
    print(f"  输出: {out}  弃题: {dropped}  报告: {md}")


def _default_qc_path(inp):
    return inp[:-6] + ".qc.jsonl" if inp.lower().endswith(".jsonl") else inp + ".qc.jsonl"


if __name__ == "__main__":
    main()