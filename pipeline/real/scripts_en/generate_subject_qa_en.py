#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
英文 wiki 学科契合生题(2026-08-06)。

复用中文增强流程:种子已预存段落级 reference(ref_extract en,[120,800])→
生题 prompt 注入学科契合 + 人物唯一性(英文化)→ OpenAI-compatible API 生题器(Kimi-K2.5)→
判可答性给金标 → 英文 quality gates(题长/疑问句/泄底/去重/图片/金标格式)→
学科等配额 + h_score normal 降采样到 target → v1 CSV+easyread。

主循环:复用 scripts_zh.generate_subject_qa.downsample_normal / utils.generate_question_zh.difficulty_of。
build_subpool 英文无 region → 内联 h_score normal 子池抽样。
gates:lint/is_image_ref 英文化(ref_cleaner.answer_format_guard / QDeduper 语言中性可复用)。

用法:
  python scripts_en/generate_subject_qa_en.py --seeds data/wiki_data/seeds_en.jsonl \
      --target 1000 --output data/wiki_data/precise_qa_en.jsonl
"""
import os
import sys
import re
import json
import math
import random
import argparse
import collections
import datetime as _dt
import itertools

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

import jsonlines  # noqa: E402
from tqdm.contrib.concurrent import thread_map  # noqa: E402
from utils import model_api as lm  # noqa: E402
from utils.ref_cleaner import answer_format_guard  # noqa: E402  (语言中性:查格式残留)
from utils.query_gates import QDeduper  # noqa: E402  (语言中性)
from utils.generate_question_zh import difficulty_of  # noqa: E402  (h_score_cat→hard/medium/easy)
from scripts_en.subject_map_en import A3_ORDER_EN  # noqa: E402
from scripts_zh.generate_subject_qa import downsample_normal  # noqa: E402
from utils.bench_extinfo_csv import write_v1_with_easyread  # noqa: E402

JUDGE_RETRIES = 5

# ---------- 英文生题 prompt(学科契合 + 人物唯一性,返回 JSON {title, question}) ----------
GEN_PROMPT_EN = (
    'You are a question generator. I will provide a reference passage about "{wiki_title}". '
    'Generate ONE factual knowledge question based on the reference. Requirements:\n'
    '1. The question must be fully answerable using ONLY the reference.\n'
    '2. The question must be objective, not open-ended.\n'
    '3. The question must be concise.\n'
    '4. The question requires no additional information to answer.\n'
    '5. The answer must be a single word or a short phrase.\n'
    '6. The question must have exactly one correct answer.\n'
    '7. The question is text-only: it must NOT depend on any image, illustration, photo or table.\n'
    '8. **Subject fit**: this article belongs to the subject "{tag_chain}". Ask about facts within '
    'this subject domain (achievements/contributions/identity/works). For person articles, ask about '
    'their subject-domain facts, NOT generic attributes (height/weight/jersey number/blood type).\n'
    '9. **Person uniqueness**: if the article is about a person, the question MUST include a '
    'disambiguating identifier (era/century/birth year/nationality/profession-field/notable work) '
    'so it cannot be confused with a different historical figure of the same name. '
    'Example: "What did 19th-century American journalist Georgia Hopley ..." NOT just "What did Hopley ...".\n'
    'Reference:\n{section}\n'
    'Reply with ONLY a JSON object, no explanation: {{"title": "<short main noun, e.g. a name/place/event>", "question": "<question>"}}'
)

ANS_PROMPT_EN = (
    'Judge the answerability and answer the question. I provide a question and a reference document. '
    'Judge whether the question is fully answerable based ONLY on the reference document (i.e. the answer is contained in it). '
    'If yes, reply with ONLY the answer, no explanation. '
    'If no, reply with ONLY "unanswerable".\n\n'
    'Reference document: {ref_document}\n\nQuestion: {question}'
)


# ---------- 英文门控 ----------
_QMARK_RE = re.compile(r"[?？]")
_INTERROG_START = ("Who", "What", "When", "Where", "Which", "How", "Why", "Whose",
                   "Is", "Are", "Was", "Were", "Do", "Does", "Did", "Can", "Could",
                   "Should", "Would", "May", "Might", "Name", "List")
_PUNCT = "，。,；;:：（(）《》【】「」\"'`、 \t\n?？！！.!?;'-_/"
_REF_DEIXIS_EN = re.compile(r"\b(the (image|figure|picture|diagram|table|chart|passage|text|article|above|below)|"
                            r"this (image|figure|picture|diagram|table|chart|passage|text)|"
                            r"shown (above|below|in the)|as (shown|depicted|seen)|see (image|figure|table)|"
                            r"in the (image|figure|picture|diagram|table))\b", re.IGNORECASE)
_IMG_REF_EN = re.compile(r"\b(the (image|figure|picture|diagram|photo)|shown (below|above)|"
                         r"as (shown|depicted)|see (image|figure|table)|in the (image|figure|picture|photo))\b",
                         re.IGNORECASE)
_YESNO_EN = re.compile(r"^(is|are|was|were|do|does|did|can|could|should|would)\b .*\b\?$", re.IGNORECASE)


def _strip_punct(s):
    return s.translate(str.maketrans("", "", _PUNCT))


def lint_question_en(prompt, answer, max_len=120):
    """英文题门控。返回 (ok, flags)。硬弃 False;软旗 is_yesno。"""
    p = (prompt or "").strip()
    a = (answer or "").strip()
    if len(p) < 8 or len(p) > max_len:
        return False, {}
    if not _QMARK_RE.search(p) and not any(p.startswith(w + " ") or p.startswith(w) for w in _INTERROG_START):
        return False, {}
    if a:
        if _strip_punct(a) and _strip_punct(a) in _strip_punct(p):  # 答案泄底
            return False, {}
    if _REF_DEIXIS_EN.search(p):
        return False, {}
    flags = {}
    if _YESNO_EN.search(p):
        flags["is_yesno"] = True
    return True, flags


def is_image_ref_question_en(q):
    return bool(_IMG_REF_EN.search(q or ""))


def _parse_qjson(raw):
    if not raw:
        return None
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.MULTILINE).strip()
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        # 退化:取首个问号句
        qm = re.search(r"(.+?\?)\s*$", s)
        if qm:
            return {"title": "", "question": qm.group(1).strip()}
        return None
    try:
        d = json.loads(m.group(0))
        if d.get("question"):
            return {"title": (d.get("title") or "").strip(), "question": d["question"].strip()}
    except Exception:
        pass
    return None


class WikiQAEn:
    def __init__(self, q_generator=None, max_q_len=120):
        self.q_generator = q_generator  # None → OpenAI-compatible API 默认 Kimi-K2.5
        self.max_q_len = max_q_len

    def _gen_one(self, prompt, temperature, max_tokens):
        for _ in range(JUDGE_RETRIES):
            try:
                raw = lm.generate(prompt, model=self.q_generator, temperature=temperature,
                                  top_p=0.9 if temperature > 0 else 1.0, max_tokens=max_tokens)
                return raw
            except Exception:
                continue
        return ""

    def per_bin_generation_batch(self, wiki_data, output_path, need, deduper=None, quality_gates_enabled=True):
        os.makedirs("/".join(output_path.split("/")[:-1]) or ".", exist_ok=True)
        target = need
        random.shuffle(wiki_data)
        pool_idx = 0
        kept = 0
        with jsonlines.open(output_path, "a") as writer:
            round_no = 0
            while kept < target and pool_idx < len(wiki_data):
                round_no += 1
                want = int((target - kept) * 2.2) + 5
                batch = wiki_data[pool_idx: pool_idx + want]
                pool_idx += len(batch)
                if not batch:
                    break

                objs, q_prompts = [], []
                for line in batch:
                    section = (line.get("reference") or "").strip()
                    if not section or len(section) < 80:
                        continue
                    a3 = line.get("tag_A3"); a1 = line.get("tag_A1")
                    tag_chain = f"{a1 or ''} / {a3 or ''}" if (a1 or a3) else "unspecified (answer per reference topic)"
                    objs.append({
                        "title": line["title"],
                        "h_score_cat": line.get("h_score_cat", -1),
                        "difficulty": difficulty_of(line.get("h_score_cat", -1)),
                        "region": "foreign",  # 英文无 region 标注,默认 foreign
                        "pageid": line.get("pageid", -1),
                        "categories": line.get("categories", []),
                        "knowledge_source": line.get("source", "enwiki.official"),
                        "reference": section,
                        "tag_A1": a1, "tag_A2": line.get("tag_A2"), "tag_A3": a3,
                    })
                    q_prompts.append(GEN_PROMPT_EN.format(wiki_title=line["title"], section=section, tag_chain=tag_chain))

                raw_qs = thread_map(
                    lambda p: self._gen_one(p, 0.7, 1024), q_prompts,
                    max_workers=lm.get_workers("gen"), desc=f"en-genQ@r{round_no}")

                parsed = []
                img_rej = lint_rej = parse_fail = 0
                for obj, raw in zip(objs, raw_qs):
                    qo = _parse_qjson(raw)
                    if qo is None or not qo.get("question"):
                        parse_fail += 1; continue
                    q = qo["question"]
                    if quality_gates_enabled and is_image_ref_question_en(q):
                        img_rej += 1; continue
                    ok, flags = lint_question_en(q, "", self.max_q_len)
                    if not ok:
                        lint_rej += 1; continue
                    obj["prompt"] = q
                    obj["title"] = (qo.get("title") or "")[:40]
                    if flags:
                        obj["quality_flags"] = flags
                    parsed.append(obj)
                if img_rej or lint_rej or parse_fail:
                    # logger 在中文侧有;英文侧静默统计
                    pass
                if not parsed:
                    continue

                # 判可答性 + 金标
                a_prompts = [ANS_PROMPT_EN.format(ref_document=o["reference"], question=o["prompt"]) for o in parsed]
                raw_as = thread_map(
                    lambda p: self._gen_one(p, 0.3, 512), a_prompts,
                    max_workers=lm.get_workers("gen"), desc=f"en-genA@r{round_no}")

                for o, a in zip(parsed, raw_as):
                    if kept >= target:
                        break
                    ans = self._justify_answer(a)
                    if ans == -1:
                        continue
                    if quality_gates_enabled:
                        if not answer_format_guard(ans):
                            continue
                        ok, flags = lint_question_en(o["prompt"], ans, self.max_q_len)
                        if not ok:
                            continue
                        if deduper is not None and deduper.is_dup(o["prompt"]):
                            continue
                    o["answer"] = ans
                    writer.write(o)
                    if deduper is not None:
                        deduper.add(o["prompt"])
                    kept += 1
        return kept

    @staticmethod
    def _justify_answer(reply):
        if not reply:
            return -1
        r = reply.strip()
        rlow = r.lower()
        if "unanswerable" in rlow or rlow.startswith("unfortunately") or rlow.startswith("i'm sorry") or rlow.startswith("i cannot"):
            return -1
        # 英文短答:词数 ≤10
        words = r.split()
        if len(words) > 10:
            return -1
        # 过滤带解释的(含换行/多个句号)
        if "\n" in r or r.count(".") >= 2:
            return -1
        return r


def _normal_w(sigma=2.0):
    xs = [math.exp(-((c - 4.5) ** 2) / (2 * sigma * sigma)) for c in range(10)]
    s = sum(xs)
    return [x / s for x in xs]


def _build_subpool_en(pool, need, overshoot=3.0):
    """英文子池:无 region,按 h_score_cat normal 分散抽样到大 subpool。"""
    target_size = int(need * overshoot) + 8
    if len(pool) <= target_size:
        return list(pool)
    random.shuffle(pool)
    w = _normal_w(2.0)
    by_cat = collections.defaultdict(list)
    for r in pool:
        by_cat[r.get("h_score_cat", -1)].append(r)
    want = {c: int(target_size * w[c]) for c in range(10)}
    want[5] += target_size - sum(want.values())  # 补四舍五入
    sub = []
    iters = {c: iter(by_cat.get(c, [])) for c in range(10)}
    for c in range(10):
        for _ in range(want.get(c, 0)):
            try:
                sub.append(next(iters[c]))
            except StopIteration:
                pass
    if len(sub) < target_size:
        flat = list(itertools.chain.from_iterable(by_cat.values()))
        have = set(id(x) for x in sub)
        for r in flat:
            if len(sub) >= target_size:
                break
            if id(r) not in have:
                sub.append(r)
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="data/wiki_data/seeds_en.jsonl")
    ap.add_argument("--output", default="data/wiki_data/precise_qa_en.jsonl")
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--q_generator", default=None)
    ap.add_argument("--max_q_len", type=int, default=120)
    ap.add_argument("--overshoot", type=float, default=2.0)
    ap.add_argument("--enforce_normal", action="store_true", default=True)
    args = ap.parse_args()

    if args.enforce_normal and os.path.exists(args.output):
        os.remove(args.output)
    rows = [json.loads(l) for l in open(args.seeds, encoding="utf-8") if l.strip()]
    by_subj = collections.defaultdict(list)
    for r in rows:
        a3 = r.get("tag_A3")
        if a3:
            by_subj[a3].append(r)
    subjects = [s for s in A3_ORDER_EN if s in by_subj]
    n_subj = len(subjects)
    print(f"  {len(rows)} 粒 → {n_subj} 个英文学科桶")

    base = args.target // n_subj
    remainder = args.target - base * n_subj
    quota = {s: base + (1 if i < remainder else 0) for i, s in enumerate(subjects)}
    print(f"  base={base}/学科, remainder={remainder}, 配额总和={sum(quota.values())}(目标 {args.target})")

    qa = WikiQAEn(q_generator=args.q_generator, max_q_len=args.max_q_len)
    deduper = QDeduper(threshold=0.9)
    print(f"英文生题门控启用:gold-guard + lint_en + dedup + image-ref_en + 题长≤{args.max_q_len}; 学科契合+人物唯一性prompt; 5重试")
    total = 0
    per_subj = {}
    for s in subjects:
        pool = by_subj[s]
        need_gen = int(quota[s] * args.overshoot) if args.enforce_normal else quota[s]
        subpool = _build_subpool_en(pool, need_gen, overshoot=3.0)
        kept = qa.per_bin_generation_batch(subpool, args.output, need=need_gen, deduper=deduper, quality_gates_enabled=True)
        per_subj[s] = kept
        total += kept
        show = need_gen if args.enforce_normal else quota[s]
        print(f"  学科 {s}: 池{len(pool)}→子池{len(subpool)} → 出题 {kept}/{show} | 累计 {total}/{args.target}")

    # enforce_normal 降采样到 target
    if args.enforce_normal:
        raw = [json.loads(l) for l in open(args.output, encoding="utf-8") if l.strip()] if os.path.exists(args.output) else []
        print(f"\n[enforce_normal] raw={len(raw)} → 降采样到 {args.target}")
        selected, stat = downsample_normal(raw, args.target)
        random.shuffle(selected)
        with open(args.output, "w", encoding="utf-8") as f:
            for r in selected:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[enforce_normal] 写入 {len(selected)} 题(normal cat 强制)")

    # v1 CSV + easyread
    out = [json.loads(l) for l in open(args.output, encoding="utf-8") if l.strip()] if os.path.exists(args.output) else []
    stem = args.output[:-6] if args.output.lower().endswith(".jsonl") else args.output
    try:
        v1p, easy = write_v1_with_easyread(out, stem + ".v1.csv")
        print(f"v1 CSV: {v1p}({len(out)} 行)  easyread: {easy}")
    except Exception as e:
        print(f"[warn] v1 CSV 写入失败: {e}")

    cat_dist = collections.Counter(r.get("h_score_cat") for r in out)
    a3_dist = collections.Counter(r.get("tag_A3") for r in out)
    print(f"\n产出 {len(out)} 题;h_score_cat: " + " ".join(f"{c}:{cat_dist.get(c,0)}" for c in range(10)))
    print(f"学科覆盖 {len(a3_dist)}/{n_subj}; 少量学科: {a3_dist.most_common()[-5:]}")


if __name__ == "__main__":
    main()