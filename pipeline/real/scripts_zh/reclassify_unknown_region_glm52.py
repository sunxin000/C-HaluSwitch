#!/usr/bin/env python3
"""Use GLM-5.2 to reclassify final-benchmark rows whose region is unknown.

The allowed labels are domestic, foreign, and unknown.  The script is
resumable and only writes benchmark files when every target has a valid result.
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


os.environ.setdefault("enable_thinking", "false")
os.environ.setdefault("disable_thinking_mode", "none")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import model_api as lm  # noqa: E402


MODEL = "GLM-5.2"
FINAL_CSV = ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_uncertain_filtered.csv"
SIMPLE_CSV = ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_filtered.csv"
SIMPLE_JSONL = ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_filtered.jsonl"
SOURCE_JSONL = ROOT / "data/zh_wiki/precise_qa_zh.subject5500.jsonl"
RESULT_JSONL = ROOT / "output/zh/precise_qa_subject5500/region_unknown_validation_glm52.jsonl"
CHANGES_CSV = ROOT / "output/zh/precise_qa_subject5500/region_unknown_validation_glm52.changes.csv"
SUMMARY_JSON = ROOT / "output/zh/precise_qa_subject5500/region_unknown_validation_glm52.summary.json"
VALID = {"domestic", "foreign", "unknown"}
WRITE_LOCK = threading.Lock()
RUN_STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")


PROMPT = """你是中文事实问答基准的地域标签审核员。请根据题目、金标答案及辅助材料，判断知识点主要属于国内、国外，还是没有明确地域归属。

【三类标签】
- domestic：主要与中国相关，包含中国大陆、香港、澳门、台湾的人物、地点、机构、作品、历史、文化或事件。
- foreign：主要与中国以外的国家或地区相关的人物、地点、机构、作品、历史、文化或事件。
- unknown：自然科学、数学、技术、通用概念等没有明确国家/地区归属的知识，或现有信息不足以可靠判断国内/国外。

【规则】
1. 判断问题实际考查的知识点，而不是只看词条标题。
2. 明确出现国家、地区、城市、机构国别、人物国籍或特定地域历史时，应优先判 domestic/foreign。
3. 港澳台统一判 domestic。
4. 跨国组织、全球性活动或多国共同知识，如果问题没有指向某一国家或地区，判 unknown。
5. 证据不足或存在歧义时保持 unknown，不要猜测。

【标题】{title}
【问题】{question}
【金标答案】{answer}
【维基分类】{categories}
【参考文本】{reference}

只返回 JSON，不要附加文字：
{{"region":"domestic|foreign|unknown","confidence":"high|medium|low","reason":"一句简短理由"}}"""


def stable_id(prompt: str, answer: str) -> str:
    return hashlib.sha256(f"{prompt.strip()}\0{answer.strip()}".encode("utf-8")).hexdigest()[:20]


def parse_json(raw: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.M)
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    region = str(obj.get("region", "")).strip().lower()
    if region not in VALID:
        return {}
    confidence = str(obj.get("confidence", "")).strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "unspecified"
    return {
        "region": region,
        "confidence": confidence,
        "reason": str(obj.get("reason", "")).strip()[:300],
    }


def compact(text: str, limit: int) -> str:
    value = (text or "").replace("\n", " ").strip()
    return value if len(value) <= limit else value[:limit] + "…"


def classify(row: dict, attempts: int = 5) -> dict:
    prompt = PROMPT.format(
        title=compact(row.get("title", ""), 120),
        question=compact(row.get("prompt", ""), 500),
        answer=compact(row.get("label", ""), 240),
        categories=compact(row.get("categories", ""), 600),
        reference=compact(row.get("reference", ""), 1200),
    )
    last_raw = ""
    for attempt in range(1, attempts + 1):
        try:
            last_raw = lm.generate(prompt, model=MODEL, temperature=0.0, max_tokens=192)
        except Exception as exc:
            last_raw = f"_CALL_ERROR:{type(exc).__name__}:{exc}"
        parsed = parse_json(last_raw)
        if parsed:
            return {
                "id": stable_id(row["prompt"], row["label"]),
                "num": row.get("num", ""),
                "prompt": row["prompt"],
                "answer": row["label"],
                "old_region": "unknown",
                "new_region": parsed["region"],
                "confidence": parsed["confidence"],
                "reason": parsed["reason"],
                "status": "ok",
                "attempt": attempt,
                "model": MODEL,
            }
        time.sleep(0.4 * attempt)
    return {
        "id": stable_id(row["prompt"], row["label"]),
        "num": row.get("num", ""),
        "prompt": row["prompt"],
        "answer": row["label"],
        "old_region": "unknown",
        "new_region": "unknown",
        "confidence": "unspecified",
        "reason": f"无法解析：{last_raw[:180]}",
        "status": "error",
        "attempt": attempts,
        "model": MODEL,
    }


def load_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def load_previous(path: Path) -> dict[str, dict]:
    result = {}
    if not path.exists():
        return result
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "ok" and row.get("new_region") in VALID:
                result[row["id"]] = row
    return result


def append_result(row: dict) -> None:
    RESULT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, RESULT_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def atomic_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def backup(path: Path) -> Path:
    target = path.with_name(f"{path.name}.pre_region_glm52_{RUN_STAMP}.bak")
    shutil.copy2(path, target)
    return target


def apply_csv(path: Path, decisions: dict[tuple[str, str], str]) -> tuple[int, Path]:
    fields, rows = load_csv(path)
    changed = 0
    for row in rows:
        key = (row.get("prompt", "").strip(), row.get("label", "").strip())
        if key in decisions:
            row["region"] = decisions[key]
            changed += 1
    bak = backup(path)
    atomic_csv(path, fields, rows)
    return changed, bak


def apply_jsonl(path: Path, decisions: dict[tuple[str, str], str]) -> tuple[int, Path]:
    # Iterate physical JSONL records. ``str.splitlines()`` also splits on some
    # Unicode separators that can legally occur inside a JSON string.
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    changed = 0
    for row in rows:
        key = (str(row.get("prompt", "")).strip(), str(row.get("answer", "")).strip())
        if key in decisions:
            row["region"] = decisions[key]
            changed += 1
    bak = backup(path)
    atomic_jsonl(path, rows)
    return changed, bak


def write_changes(results: list[dict]) -> None:
    fields = [
        "id", "num", "prompt", "answer", "old_region", "new_region",
        "confidence", "reason", "status", "attempt", "model",
    ]
    atomic_csv(CHANGES_CSV, fields, results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.apply and args.limit:
        parser.error("--apply cannot be combined with --limit")

    _, final_rows = load_csv(FINAL_CSV)
    current_unknown = [row for row in final_rows if row.get("region") == "unknown"]
    previous = load_previous(RESULT_JSONL)
    # A previous apply can have updated CSVs before a later auxiliary-file sync
    # fails.  In apply mode, recover the complete original target set from the
    # persisted valid judgments instead of only looking at still-unknown rows.
    final_keys = {
        (row.get("prompt", "").strip(), row.get("label", "").strip()) for row in final_rows
    }
    if args.apply:
        target_ids = {
            rid for rid, row in previous.items()
            if (row.get("prompt", "").strip(), row.get("answer", "").strip()) in final_keys
        }
        targets = [
            row for row in final_rows
            if stable_id(row.get("prompt", ""), row.get("label", "")) in target_ids
        ]
    else:
        targets = current_unknown
    pending = [row for row in targets if stable_id(row["prompt"], row["label"]) not in previous]
    if args.limit:
        pending = pending[: args.limit]
    print(
        f"[region] targets={len(targets)} existing={len(previous)} pending={len(pending)} "
        f"model={MODEL} workers={args.workers}", flush=True
    )
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(classify, row): row for row in pending}
        for future in as_completed(futures):
            result = future.result()
            append_result(result)
            previous[result["id"]] = result
            completed += 1
            if completed % 20 == 0 or completed == len(pending):
                print(f"[region] completed={completed}/{len(pending)}", flush=True)

    results = [previous.get(stable_id(row["prompt"], row["label"]), {}) for row in targets]
    errors = [row for row in results if row.get("status") != "ok"]
    valid_results = [row for row in results if row.get("status") == "ok"]
    if len(valid_results) == len(targets):
        atomic_jsonl(RESULT_JSONL, valid_results)
        write_changes(valid_results)
    distribution = collections.Counter(row.get("new_region") for row in valid_results)
    confidence = collections.Counter(row.get("confidence") for row in valid_results)
    summary = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "model": MODEL,
        "target_csv": str(FINAL_CSV.relative_to(ROOT)),
        "target_unknown": len(targets),
        "valid": len(valid_results),
        "errors": len(errors),
        "new_region_distribution": dict(distribution),
        "confidence": dict(confidence),
        "applied": False,
        "updated": {},
        "backups": [],
    }
    if args.apply:
        if errors or len(valid_results) != len(targets):
            raise RuntimeError(f"results incomplete: valid={len(valid_results)} errors={len(errors)}")
        decisions = {
            (row["prompt"].strip(), row["answer"].strip()): row["new_region"]
            for row in valid_results
        }
        updated = {}
        backups = []
        for path in (FINAL_CSV, SIMPLE_CSV):
            count, bak = apply_csv(path, decisions)
            updated[str(path.relative_to(ROOT))] = count
            backups.append(str(bak.relative_to(ROOT)))
        for path in (SIMPLE_JSONL, SOURCE_JSONL):
            try:
                count, bak = apply_jsonl(path, decisions)
            except json.JSONDecodeError as exc:
                updated[str(path.relative_to(ROOT))] = f"skipped: invalid JSONL ({exc})"
            else:
                updated[str(path.relative_to(ROOT))] = count
                backups.append(str(bak.relative_to(ROOT)))
        if updated[str(FINAL_CSV.relative_to(ROOT))] != len(targets):
            raise RuntimeError("final CSV did not update every target")
        summary["applied"] = True
        summary["updated"] = updated
        summary["backups"] = backups
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
