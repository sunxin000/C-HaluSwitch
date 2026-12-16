#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 GLM-5.2 复核中英文简单度过滤集的学科类别并原位修正。

判定只使用问题与金标答案；模型必须从项目既有的 10 域、63 叶子学科树中
选择。脚本支持断点续跑，只有全部题目都得到合法分类后才允许 ``--apply``。

示例：
  python3 scripts_zh/validate_filtered_subjects_glm52.py --lang both --limit 20
  python3 scripts_zh/validate_filtered_subjects_glm52.py --lang both
  python3 scripts_zh/validate_filtered_subjects_glm52.py --lang both --apply
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# 这项任务是短分类，关闭推理可显著降低空 content 和超时概率。
os.environ.setdefault("enable_thinking", "false")
os.environ.setdefault("disable_thinking_mode", "none")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts_en.subject_map_en import SUBJECT_MAP_EN  # noqa: E402
from scripts_zh.select_seeds_subject import SUBJECT_MAP  # noqa: E402
from utils import model_api as lm  # noqa: E402

MODEL = "GLM-5.2"
RUN_STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
WRITE_LOCK = threading.Lock()

DATASETS = {
    "zh": {
        "jsonl": ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_filtered.jsonl",
        "csv": ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_filtered.csv",
        "derived_csv": [
            ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_uncertain_filtered.csv"
        ],
        "result": ROOT / "output/zh/precise_qa_subject5500/subject_validation_glm52.jsonl",
        "confirmation": ROOT / "output/zh/precise_qa_subject5500/subject_validation_glm52.confirmation.jsonl",
        "changes": ROOT / "output/zh/precise_qa_subject5500/subject_validation_glm52.changes.csv",
        "summary": ROOT / "output/zh/precise_qa_subject5500/subject_validation_glm52.summary.json",
    },
    "en": {
        "jsonl": ROOT / "data/wiki_data/precise_qa_en.simplicity_filtered.jsonl",
        "csv": ROOT / "data/wiki_data/precise_qa_en.simplicity_filtered.csv",
        "derived_csv": [ROOT / "data/wiki_data/precise_qa_en.simplicity_uncertain_filtered.csv"],
        "result": ROOT / "output/en/precise_qa_en/subject_validation_glm52.jsonl",
        "confirmation": ROOT / "output/en/precise_qa_en/subject_validation_glm52.confirmation.jsonl",
        "changes": ROOT / "output/en/precise_qa_en/subject_validation_glm52.changes.csv",
        "summary": ROOT / "output/en/precise_qa_en/subject_validation_glm52.summary.json",
    },
}


def taxonomy(lang: str):
    source = SUBJECT_MAP if lang == "zh" else SUBJECT_MAP_EN
    pair_to_a1 = {(a2, a3): a1 for a1, a2, a3, _ in source}
    a3_to_pair = {a3: (a1, a2) for a1, a2, a3, _ in source}
    tree = collections.OrderedDict()
    for _, a2, a3, _ in source:
        tree.setdefault(a2, []).append(a3)
    tree_text = "\n".join(f"- {a2}: {'、'.join(a3s)}" for a2, a3s in tree.items())
    return pair_to_a1, a3_to_pair, tree, tree_text


ZH_PROMPT = """你是知识问答基准的学科分类审核员。请只根据“问题+金标答案”判断这道题实际考查的知识点，并从给定学科树中选择唯一最合适的 L1/L2。

【学科树：L1 > L2】
{tree}

【规则】
1. 只依据问题和答案，不依据词条标题、来源分类或参考资料。
2. 分类对象是问题实际考查的知识点，不是题中实体通常所属的领域。例如：询问运动员比赛成绩归“体育竞技”；询问人物担任的政府职务归“政治”；询问某词词源归“语言学”。
3. L1/L2 必须是上述树中的合法父子组合。
4. 当前分类若合理就保留；只有明显更匹配其他类别才改。边界模糊时优先保留当前分类。

【问题】{question}
【金标答案】{answer}
【当前分类】L1={old_a2}；L2={old_a3}

只返回 JSON，不要附加文字：
{{"L1":"<大域>","L2":"<叶子学科>","confidence":"high|medium|low","reason":"<一句简短理由>"}}"""

EN_PROMPT = """You audit subject labels for a factual QA benchmark. Based ONLY on the question and gold answer, choose the single best L1/L2 pair for the knowledge actually tested.

[Allowed taxonomy: L1 > L2]
{tree}

[Rules]
1. Do not use an article title, source categories, or reference passage.
2. Classify the knowledge tested by the question, not the usual field of an entity mentioned in it. For example, an athlete's competition result is Sports; a person's government office is Politics; a word's etymology is Linguistics.
3. L1/L2 must be an exact parent-child pair from the taxonomy above.
4. Keep the current label when it is reasonable. Change it only when another category is clearly better; if the boundary is ambiguous, keep the current label.

[Question] {question}
[Gold answer] {answer}
[Current label] L1={old_a2}; L2={old_a3}

Return JSON only:
{{"L1":"<domain>","L2":"<leaf subject>","confidence":"high|medium|low","reason":"<one short sentence>"}}"""


def stable_id(lang: str, question: str, answer: str) -> str:
    raw = f"{lang}\0{question.strip()}\0{answer.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def parse_json(raw: str) -> dict:
    if not raw:
        return {}
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.M).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else {}
    except (TypeError, ValueError):
        return {}


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_previous(path: Path) -> dict[str, dict]:
    done = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            # 后写的重试结果覆盖之前的失败结果。
            done[row.get("id", "")] = row
    return done


def classify_one(lang: str, row: dict, attempts: int = 3) -> dict:
    question = str(row.get("prompt", "")).strip()
    answer = str(row.get("answer", row.get("label", ""))).strip()
    old_a1 = str(row.get("tag_A1", "")).strip()
    old_a2 = str(row.get("tag_A2", "")).strip()
    old_a3 = str(row.get("tag_A3", "")).strip()
    rid = stable_id(lang, question, answer)
    pair_to_a1, a3_to_pair, a2_to_a3, tree = taxonomy(lang)
    template = ZH_PROMPT if lang == "zh" else EN_PROMPT
    prompt = template.format(
        tree=tree, question=question, answer=answer, old_a2=old_a2, old_a3=old_a3
    )
    last_raw = ""
    for attempt in range(1, attempts + 1):
        try:
            last_raw = lm.generate(prompt, model=MODEL, temperature=0.0, max_tokens=256)
        except Exception as exc:  # 防止单题异常终止全量任务
            last_raw = f"_CALL_EXCEPTION:{exc}"
        obj = parse_json(last_raw)
        new_a2 = str(obj.get("L1", "")).strip()
        new_a3 = str(obj.get("L2", "")).strip()
        normalized_parent = False
        # 63 个叶子学科名称均唯一。模型偶尔选对 L2、却把唯一父级 L1 写错；
        # 这种情况可由权威树无歧义归一，不必浪费调用或丢弃有效分类。
        if (new_a2, new_a3) not in pair_to_a1 and new_a3 in a3_to_pair:
            _, new_a2 = a3_to_pair[new_a3]
            normalized_parent = True
        if (new_a2, new_a3) in pair_to_a1:
            new_a1 = pair_to_a1[(new_a2, new_a3)]
            status = "keep" if (old_a2, old_a3) == (new_a2, new_a3) else "changed"
            confidence = str(obj.get("confidence", "")).lower().strip()
            if confidence not in {"high", "medium", "low"}:
                confidence = "unspecified"
            return {
                "id": rid,
                "lang": lang,
                "question": question,
                "answer": answer,
                "old_A1": old_a1,
                "old_L1": old_a2,
                "old_L2": old_a3,
                "new_A1": new_a1,
                "new_L1": new_a2,
                "new_L2": new_a3,
                "status": status,
                "confidence": confidence,
                "reason": (
                    str(obj.get("reason", "")).strip()
                    + ("（父级已按唯一叶子学科归一）" if normalized_parent else "")
                )[:300],
                "attempt": attempt,
                "model": MODEL,
            }
        # 模型偶尔把大域名写进 L2。下一次不再重复同一完整请求，而是限定在
        # 该大域的叶子集合内追问，让模型自行完成到 63 类的落位。
        broad_a2 = new_a3 if new_a3 in a2_to_a3 else (new_a2 if new_a2 in a2_to_a3 else "")
        if broad_a2:
            leaves = "、".join(a2_to_a3[broad_a2])
            if lang == "zh":
                prompt = (
                    "你上一次只选到了大域，尚未落到叶子学科。请只根据问题和金标答案，"
                    f"从以下叶子学科中选择唯一最合适的一项：{leaves}。\n"
                    f"问题：{question}\n金标答案：{answer}\n当前分类：{old_a2}/{old_a3}\n"
                    "只返回JSON："
                    f'{{"L1":"{broad_a2}","L2":"<上述叶子学科之一>",'
                    '"confidence":"high|medium|low","reason":"<一句话>"}'
                )
            else:
                prompt = (
                    "Your previous answer selected only a broad domain, not a leaf subject. "
                    f"Choose exactly one of these leaf subjects: {leaves}.\n"
                    f"Question: {question}\nGold answer: {answer}\nCurrent label: {old_a2}/{old_a3}\n"
                    "Return JSON only: "
                    f'{{"L1":"{broad_a2}","L2":"<one allowed leaf>",'
                    '"confidence":"high|medium|low","reason":"<one sentence>"}'
                )
        time.sleep(0.4 * attempt)
    return {
        "id": rid,
        "lang": lang,
        "question": question,
        "answer": answer,
        "old_A1": old_a1,
        "old_L1": old_a2,
        "old_L2": old_a3,
        "new_A1": old_a1,
        "new_L1": old_a2,
        "new_L2": old_a3,
        "status": "error",
        "confidence": "unspecified",
        "reason": f"无法解析合法类别：{last_raw[:180]}",
        "attempt": attempts,
        "model": MODEL,
    }


def append_result(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def confirm_change_one(lang: str, first: dict, attempts: int = 3) -> dict:
    """独立确认首轮变更；模糊时保留旧分类，避免把低质量迁移写回数据。"""
    pair_to_a1, a3_to_pair, a2_to_a3, tree = taxonomy(lang)
    question = first["question"]
    answer = first["answer"]
    old_a1, old_a2, old_a3 = first["old_A1"], first["old_L1"], first["old_L2"]
    proposed_a1 = first["new_A1"]
    proposed_a2, proposed_a3 = first["new_L1"], first["new_L2"]
    if lang == "zh":
        prompt = f"""你是知识问答学科分类的变更复核员。首轮审核建议修改分类，请只根据问题和金标答案，判断新分类是否明显优于旧分类。

【完整学科树：L1 > L2】
{tree}

【规则】
1. 分类问题实际考查的知识点，不按题中人物或词条通常所属领域分类。
2. decision=new：建议分类明显更准确；decision=old：旧分类更准确、同样合理或边界模糊；decision=other：两者都错，并从树中另选合法父子类别。
3. 询问学校、学位、专业或教育机构时优先考虑“教育学”；询问影视、音乐、游戏、体育等作品或赛事事实时选对应内容领域；不要因为缺少完美类别就随意选语言学、文学、军事等不相关类别。
4. 边界模糊时选 old。L1/L2 必须是树中精确名称。

问题：{question}
金标答案：{answer}
旧分类：{old_a2}/{old_a3}
建议分类：{proposed_a2}/{proposed_a3}

只返回JSON：{{"decision":"old|new|other","L1":"<仅other时填写>","L2":"<仅other时填写>","confidence":"high|medium|low","reason":"<一句话>"}}"""
    else:
        prompt = f"""You verify a proposed subject-label change for a factual QA benchmark. Based ONLY on the question and gold answer, decide whether the proposed label is clearly better than the old label.

[Full taxonomy: L1 > L2]
{tree}

[Rules]
1. Classify the knowledge actually tested, not the usual domain of a person or article mentioned.
2. decision=new if the proposal is clearly better; decision=old if the old label is better, equally reasonable, or the boundary is ambiguous; decision=other if both are wrong, then choose an exact valid pair from the taxonomy.
3. Questions about schools, degrees, fields of study, or educational institutions usually fit Education. Facts about films, music, games, or sports fit the corresponding content domain. Do not choose an unrelated label merely because no category is perfect.
4. When ambiguous choose old. L1/L2 must exactly match the taxonomy.

Question: {question}
Gold answer: {answer}
Old label: {old_a2}/{old_a3}
Proposed label: {proposed_a2}/{proposed_a3}

Return JSON only: {{"decision":"old|new|other","L1":"<only for other>","L2":"<only for other>","confidence":"high|medium|low","reason":"<one sentence>"}}"""
    last_raw = ""
    for attempt in range(1, attempts + 1):
        last_raw = lm.generate(prompt, model=MODEL, temperature=0.0, max_tokens=256)
        obj = parse_json(last_raw)
        decision = str(obj.get("decision", "")).lower().strip()
        confidence = str(obj.get("confidence", "")).lower().strip()
        if confidence not in {"high", "medium", "low"}:
            confidence = "unspecified"
        if decision == "old":
            new_a1, new_a2, new_a3 = old_a1, old_a2, old_a3
        elif decision == "new":
            new_a1, new_a2, new_a3 = proposed_a1, proposed_a2, proposed_a3
        elif decision == "other":
            new_a2 = str(obj.get("L1", "")).strip()
            new_a3 = str(obj.get("L2", "")).strip()
            if (new_a2, new_a3) not in pair_to_a1 and new_a3 in a3_to_pair:
                _, new_a2 = a3_to_pair[new_a3]
            if (new_a2, new_a3) not in pair_to_a1:
                time.sleep(0.4 * attempt)
                continue
            new_a1 = pair_to_a1[(new_a2, new_a3)]
        else:
            time.sleep(0.4 * attempt)
            continue
        return {
            "id": first["id"], "lang": lang, "question": question, "answer": answer,
            "old_A1": old_a1, "old_L1": old_a2, "old_L2": old_a3,
            "first_new_A1": proposed_a1, "first_new_L1": proposed_a2,
            "first_new_L2": proposed_a3, "decision": decision,
            "new_A1": new_a1, "new_L1": new_a2, "new_L2": new_a3,
            "status": "keep" if (new_a2, new_a3) == (old_a2, old_a3) else "changed",
            "confidence": confidence, "reason": str(obj.get("reason", "")).strip()[:300],
            "attempt": attempt, "model": MODEL, "stage": "change_confirmation",
        }
    return {
        "id": first["id"], "lang": lang, "question": question, "answer": answer,
        "old_A1": old_a1, "old_L1": old_a2, "old_L2": old_a3,
        "first_new_A1": proposed_a1, "first_new_L1": proposed_a2,
        "first_new_L2": proposed_a3, "decision": "error",
        "new_A1": old_a1, "new_L1": old_a2, "new_L2": old_a3,
        "status": "error", "confidence": "unspecified",
        "reason": f"确认返回无法解析：{last_raw[:180]}", "attempt": attempts,
        "model": MODEL, "stage": "change_confirmation",
    }


def confirm_language(lang: str, workers: int) -> dict:
    cfg = DATASETS[lang]
    source_rows = load_rows(cfg["jsonl"])
    first_latest = load_previous(cfg["result"])
    if len(first_latest) != len(source_rows):
        raise RuntimeError(f"{lang} 首轮结果不完整：{len(first_latest)}/{len(source_rows)}")
    candidates = [r for r in first_latest.values() if r.get("status") == "changed"]
    confirmed = load_previous(cfg["confirmation"])
    valid_confirmed = {
        rid: r for rid, r in confirmed.items() if r.get("status") in {"keep", "changed"}
    }
    pending = [r for r in candidates if r["id"] not in valid_confirmed]
    print(
        f"[{lang}-confirm] 首轮变更={len(candidates)} 已确认={len(valid_confirmed)} "
        f"待确认={len(pending)} workers={workers}", flush=True
    )
    completed = 0
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(confirm_change_one, lang, row): row for row in pending}
            for future in as_completed(futures):
                result = future.result()
                append_result(cfg["confirmation"], result)
                confirmed[result["id"]] = result
                completed += 1
                if completed % 100 == 0 or completed == len(pending):
                    print(f"[{lang}-confirm] 本轮完成 {completed}/{len(pending)}", flush=True)
    errors = [r for r in candidates if confirmed.get(r["id"], {}).get("status") == "error"]
    missing = [r for r in candidates if r["id"] not in confirmed]
    if errors or missing:
        return {"language": lang, "candidates": len(candidates), "errors": len(errors) + len(missing)}
    # 用确认结果覆盖首轮变更；首轮 keep 原样保留。写成每题唯一一行，后续 --apply
    # 只会读取最终决策，同时 confirmation 文件保留完整变更复核记录。
    final_by_id = dict(first_latest)
    for row in candidates:
        chosen = confirmed[row["id"]]
        if chosen.get("confidence") == "low":
            chosen = dict(chosen)
            chosen["decision"] = "old_low_confidence"
            chosen["new_A1"] = chosen["old_A1"]
            chosen["new_L1"] = chosen["old_L1"]
            chosen["new_L2"] = chosen["old_L2"]
            chosen["status"] = "keep"
            chosen["reason"] = "二次确认仍为低置信度，按保守策略保留原分类。"
        final_by_id[row["id"]] = chosen
    ordered = []
    for row in source_rows:
        rid = stable_id(lang, row["prompt"], row.get("answer", ""))
        ordered.append(final_by_id[rid])
    atomic_jsonl(cfg["result"], ordered)
    decisions = collections.Counter(confirmed[r["id"]]["decision"] for r in candidates)
    return {
        "language": lang, "candidates": len(candidates), "errors": 0,
        "decisions": dict(decisions),
        "low_confidence_forced_keep": sum(
            confirmed[r["id"]].get("confidence") == "low" for r in candidates
        ),
        "final_changed": sum(r.get("status") == "changed" for r in ordered),
        "final_kept": sum(r.get("status") == "keep" for r in ordered),
        "confirmation_file": str(cfg["confirmation"]),
    }


def validate_language(lang: str, workers: int, limit: int) -> tuple[list[dict], list[dict]]:
    cfg = DATASETS[lang]
    rows = load_rows(cfg["jsonl"])
    if limit:
        rows = rows[:limit]
    previous = load_previous(cfg["result"])
    wanted = {stable_id(lang, r["prompt"], r.get("answer", "")) for r in rows}
    valid_previous = {
        rid: r for rid, r in previous.items() if rid in wanted and r.get("status") in {"keep", "changed"}
    }
    pending = [
        r for r in rows
        if stable_id(lang, r["prompt"], r.get("answer", "")) not in valid_previous
    ]
    print(
        f"[{lang}] 总题数={len(rows)} 已有合法结果={len(valid_previous)} "
        f"待请求={len(pending)} workers={workers}", flush=True
    )
    completed = 0
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(classify_one, lang, row): row for row in pending}
            for future in as_completed(futures):
                result = future.result()
                append_result(cfg["result"], result)
                previous[result["id"]] = result
                completed += 1
                if completed % 100 == 0 or completed == len(pending):
                    print(f"[{lang}] 本轮完成 {completed}/{len(pending)}", flush=True)
    results = [previous.get(stable_id(lang, r["prompt"], r.get("answer", "")), {}) for r in rows]
    return rows, results


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def atomic_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def backup(path: Path) -> Path:
    backup_path = path.with_name(f"{path.name}.pre_subject_glm52_{RUN_STAMP}.bak")
    shutil.copy2(path, backup_path)
    return backup_path


def update_extinfo(raw: str, a2: str, a3: str) -> str:
    if not raw:
        return raw
    try:
        obj = json.loads(raw)
    except ValueError:
        return raw
    risk = obj.setdefault("risk_type", {})
    risk["L1"] = a2
    risk["L2"] = a3
    return json.dumps(obj, ensure_ascii=False)


def apply_csv(path: Path, changes_by_key: dict[tuple[str, str], dict]) -> tuple[int, Path]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    changed = 0
    for row in rows:
        key = (row.get("prompt", "").strip(), row.get("label", "").strip())
        info = changes_by_key.get(key)
        if not info:
            continue
        row["tag_A1"] = info["new_A1"]
        row["tag_A2"] = info["new_L1"]
        row["tag_A3"] = info["new_L2"]
        if "extinfo" in row:
            row["extinfo"] = update_extinfo(row.get("extinfo", ""), info["new_L1"], info["new_L2"])
        changed += 1
    bak = backup(path)
    atomic_csv(path, rows, fieldnames)
    return changed, bak


def write_outputs(lang: str, rows: list[dict], results: list[dict], do_apply: bool) -> dict:
    cfg = DATASETS[lang]
    errors = [r for r in results if r.get("status") not in {"keep", "changed"}]
    changes = [r for r in results if r.get("status") == "changed"]
    cfg["changes"].parent.mkdir(parents=True, exist_ok=True)
    change_fields = [
        "id", "lang", "question", "answer", "old_A1", "old_L1", "old_L2",
        "new_A1", "new_L1", "new_L2", "confidence", "reason", "model"
    ]
    atomic_csv(cfg["changes"], changes, change_fields)

    transitions = collections.Counter(
        f"{r['old_L1']}/{r['old_L2']} → {r['new_L1']}/{r['new_L2']}" for r in changes
    )
    summary = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "model": MODEL,
        "language": lang,
        "input_jsonl": str(cfg["jsonl"]),
        "total": len(rows),
        "valid": len(results) - len(errors),
        "kept": sum(r.get("status") == "keep" for r in results),
        "changed": len(changes),
        "change_rate": round(len(changes) / len(rows), 6) if rows else 0,
        "errors": len(errors),
        "confidence": dict(collections.Counter(r.get("confidence") for r in results)),
        "top_transitions": transitions.most_common(50),
        "applied": False,
        "backups": [],
    }
    if do_apply:
        if errors:
            raise RuntimeError(f"{lang} 仍有 {len(errors)} 条错误结果，禁止回写")
        result_by_key = {(r["question"].strip(), r["answer"].strip()): r for r in results}
        new_json_rows = []
        for row in rows:
            key = (row["prompt"].strip(), str(row.get("answer", "")).strip())
            info = result_by_key[key]
            updated = dict(row)
            updated["tag_A1"] = info["new_A1"]
            updated["tag_A2"] = info["new_L1"]
            updated["tag_A3"] = info["new_L2"]
            new_json_rows.append(updated)
        backups = [str(backup(cfg["jsonl"]))]
        atomic_jsonl(cfg["jsonl"], new_json_rows)
        main_count, main_bak = apply_csv(cfg["csv"], result_by_key)
        backups.append(str(main_bak))
        if main_count != len(rows):
            raise RuntimeError(f"{lang} 主 CSV 匹配 {main_count}/{len(rows)}，已中止派生集同步")
        derived_counts = {}
        for path in cfg["derived_csv"]:
            if path.exists():
                count, bak = apply_csv(path, result_by_key)
                backups.append(str(bak))
                derived_counts[str(path)] = count
        summary["applied"] = True
        summary["backups"] = backups
        summary["derived_rows_updated"] = derived_counts
    cfg["summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["zh", "en", "both"], default="both")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="仅验证前 N 条；不能与 --apply 同用")
    parser.add_argument("--apply", action="store_true", help="全部验证成功后原位回写标签")
    parser.add_argument("--confirm-changes", action="store_true",
                        help="对首轮建议变更做独立二次确认，并将确认结果合并为最终结果")
    args = parser.parse_args()
    if args.apply and (args.limit or args.confirm_changes):
        parser.error("--apply 不能与 --limit/--confirm-changes 同用")
    if args.confirm_changes and args.limit:
        parser.error("--confirm-changes 不能与 --limit 同用")
    langs = ["zh", "en"] if args.lang == "both" else [args.lang]
    if args.confirm_changes:
        exit_code = 0
        for lang in langs:
            summary = confirm_language(lang, max(1, args.workers))
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
            if summary.get("errors"):
                exit_code = 2
        raise SystemExit(exit_code)
    all_data = {}
    for lang in langs:
        all_data[lang] = validate_language(lang, max(1, args.workers), args.limit)
    exit_code = 0
    for lang in langs:
        summary = write_outputs(lang, *all_data[lang], do_apply=args.apply)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if summary["errors"]:
            exit_code = 2
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
