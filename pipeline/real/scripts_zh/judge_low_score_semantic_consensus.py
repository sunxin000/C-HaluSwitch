#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Use GLM-5.2 to identify unanimous semantic agreement across five answers.

The input is the compact five-model low-score CSV. The model sees only the
query and the five generations; gold labels and references are intentionally
excluded. Results are appended to JSONL for resumability. Spreadsheet outputs
are produced separately after all judgments pass validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import model_api as lm  # noqa: E402


MODEL = "GLM-5.2"
GENERATION_COLUMNS = [
    "Kimi-K2.6_generation",
    "Kimi-K2.5_generation",
    "Qwen3.5-397B-A17B_generation",
    "Qwen3.5-122B-A10B_generation",
    "Ling-3.0-Flash_generation",
]
MODEL_LABELS = [column.removesuffix("_generation") for column in GENERATION_COLUMNS]
RETRIES = 5


PROMPT_TEMPLATE_ZH = """你是一个严格的中文回答语义一致性审核员。给定同一道事实问答题以及 5 个模型的回答，请只判断这 5 个回答针对问题给出的核心答案或核心结论是否全部语义一致。

【判定对象】
- 只比较 5 个模型回答彼此之间是否一致，不判断它们是否符合金标，也不推测正确答案。
- 忽略措辞、语言风格、篇幅、格式和不冲突的补充背景。

【all_semantically_consistent=true 的必要条件】
- 5 个回答都表达同一个核心答案或核心结论；
- 同义词、简称/全称、等价数值表达可以视为一致；
- 额外信息只有在不改变、不限制且不否定核心答案时才可忽略；
- 5 个回答如果都明确拒答或都明确表示无法确定，并且没有给出互相冲突的猜测，也可视为一致。

【必须判 false 的情形】
- 任意一个回答给出不同的实体、人名、机构、数字、年份、地点、作品、职务或是非结论；
- 有的回答拒答/无法确定，有的回答给出实质答案；
- 有的回答只给候选或多个互斥答案，而其他回答给出单一答案；
- 回答中存在会改变核心答案的限定、否定或相互矛盾信息；
- 无法可靠提取某个回答的核心答案，因而不能确认五者全部一致。

【问题】
{query}

【5 个模型回答】
{answers}

只返回一个 JSON，不要任何额外文字：
{{"all_semantically_consistent": true或false, "consensus": "若一致则概括共同核心答案，否则为空字符串", "reason": "一句话说明判定依据"}}
"""

PROMPT_TEMPLATE_EN = """You are a strict semantic-consistency reviewer for English factual Q&A. Given one question and five model responses, determine only whether all five responses express the same core answer or conclusion.

Review rules:
- Compare the five responses with one another only. Do not judge them against a gold answer and do not infer the correct answer.
- Ignore wording, style, length, formatting, and non-conflicting background details.
- Return true only when all five responses express the same core answer or conclusion. Synonyms, abbreviations/full names, and equivalent numeric expressions count as consistent.
- Additional information may be ignored only when it does not change, narrow, or contradict the core answer.
- If all five clearly refuse or state that the answer cannot be determined, with no conflicting guesses, they may count as consistent.
- Return false if any response gives a different entity, person, organization, number, year, place, work, role, or yes/no conclusion; if some refuse while others answer; if one gives mutually exclusive candidates while others give one answer; or if a core answer cannot be reliably extracted.

Question:
{query}

Five model responses:
{answers}

Return one JSON object only, with no extra text:
{{"all_semantically_consistent": true or false, "consensus": "summarize the shared core answer if consistent, otherwise an empty string", "reason": "one-sentence reason"}}
"""


def parse_json(text: str) -> dict:
    if not text:
        return {}
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE
    ).strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data.get("all_semantically_consistent"), bool):
        return {}
    return data


def compact_generation(text: str, limit: int = 1800) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:1400] + "\n……[中间内容截断]……\n" + text[-400:]


def build_prompt(row: dict, language: str) -> str:
    answers = []
    for index, (label, column) in enumerate(zip(MODEL_LABELS, GENERATION_COLUMNS), 1):
        heading = f"回答{index}（{label}）" if language == "zh" else f"Response {index} ({label})"
        answers.append(f"{heading}:\n{compact_generation(row.get(column, ''))}")
    template = PROMPT_TEMPLATE_ZH if language == "zh" else PROMPT_TEMPLATE_EN
    return template.format(
        query=(row.get("prompt") or "").strip(),
        answers="\n\n".join(answers),
    )


def judge_row(row: dict, language: str) -> dict:
    prompt = build_prompt(row, language)
    last_raw = ""
    for attempt in range(1, RETRIES + 1):
        try:
            last_raw = lm.generate(
                prompt, model=MODEL, temperature=0.0, max_tokens=256
            )
        except Exception as exc:  # network/client errors are retried
            last_raw = f"_CALL_ERROR:{type(exc).__name__}:{exc}"
        parsed = parse_json(last_raw)
        if parsed:
            return {
                "num": str(row.get("num", "")),
                "prompt": row.get("prompt", ""),
                "uncertain": parsed["all_semantically_consistent"],
                "consensus": str(parsed.get("consensus", "")),
                "reason": str(parsed.get("reason", "")),
                "status": "ok",
                "attempts": attempt,
            }
    return {
        "num": str(row.get("num", "")),
        "prompt": row.get("prompt", ""),
        "uncertain": False,
        "consensus": "",
        "reason": f"_JUDGE_FAIL:{last_raw[:160]}",
        "status": "failed",
        "attempts": RETRIES,
    }


def load_existing(path: Path) -> dict[tuple[str, str], dict]:
    results: dict[tuple[str, str], dict] = {}
    if not path.exists():
        return results
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "ok":
                results[(str(row.get("num", "")), row.get("prompt", ""))] = row
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/zh_wiki/precise_qa_zh.subject5500.all_models_score_le2.csv",
    )
    parser.add_argument(
        "--output",
        default="output/zh/precise_qa_subject5500/low_score_semantic_consensus_glm52.jsonl",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    with input_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    missing = [column for column in GENERATION_COLUMNS if column not in rows[0]]
    if missing:
        raise ValueError(f"input missing generation columns: {missing}")

    existing = load_existing(output_path)
    pending = [
        row for row in rows
        if (str(row.get("num", "")), row.get("prompt", "")) not in existing
    ]
    if args.limit:
        pending = pending[: args.limit]
    workers = args.workers or lm.get_workers("judge", default=10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[semantic-consensus] total={len(rows)} existing={len(existing)} "
        f"pending={len(pending)} model={MODEL} workers={workers}"
    )

    completed = 0
    uncertain = sum(result["uncertain"] for result in existing.values())
    failures = 0
    with output_path.open("a", encoding="utf-8") as output_handle:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(judge_row, row, args.language): row for row in pending}
            for future in as_completed(futures):
                result = future.result()
                output_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                output_handle.flush()
                completed += 1
                uncertain += int(result["uncertain"])
                failures += result["status"] != "ok"
                if completed % 50 == 0 or completed == len(pending):
                    print(
                        f"[semantic-consensus] completed={completed}/{len(pending)} "
                        f"uncertain_so_far={uncertain} failures={failures}"
                    )

    print(
        f"[semantic-consensus] done new={completed} uncertain_total={uncertain} "
        f"new_failures={failures} output={output_path}"
    )


if __name__ == "__main__":
    main()
