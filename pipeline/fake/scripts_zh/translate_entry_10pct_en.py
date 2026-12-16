#!/usr/bin/env python3
"""将 entry CSV 中按 M1-M23 均衡抽取的 10% 样本翻译为英文。

仅修改选中行的 prompt、label、extinfo.false_point、extinfo.rubric 和
extinfo.language；其他字段及未选中行保持不变。输出使用 UTF-8 BOM，便于 Excel 打开。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.model_api import generate_with_system


DEFAULT_INPUT = ROOT / "data/zh_refusal/save/Hallucination_Bench_Fake_zh.csv"
DEFAULT_OUTPUT = ROOT / "data/zh_refusal/save/Hallucination_Bench_Fake_zh_en.csv"
DEFAULT_PROGRESS = (
    ROOT / "output/zh/refusal/combined_unified_1500_filtered/glm52_translation_10pct_en.jsonl"
)
EXPECTED_FIELDS = ["num", "prompt", "label", "extinfo"]
ANCHOR_KEYS = {"1", "2", "3", "4", "5"}
CJK_RE = re.compile(r"[\u3400-\u9fff]")

SYSTEM_PROMPT = """You are a professional benchmark localization editor.
Translate the supplied Chinese HalluLens sample into natural, precise English.

Hard requirements:
1. Translate only prompt, label, false_point, rubric.criteria, and rubric.anchors 1-5.
2. Preserve the prompt's false premise exactly. Never correct, soften, remove, or reveal the trap.
3. Preserve all factual distinctions, entity identities, numbers, relationships, and the 1-5 scoring direction.
4. The label must remain a concise reference truth. The false_point must remain a concise description of the false claim.
5. Use conventional English names or romanization for Chinese proper nouns. Do not leave Chinese characters.
6. Return strict JSON only, using exactly this structure:
{"prompt":"...","label":"...","false_point":"...","rubric":{"criteria":"...","anchors":{"5":"...","4":"...","3":"...","2":"...","1":"..."}}}
"""


def _method_num(method: str) -> int:
    m = re.fullmatch(r"M(\d+)", method or "")
    if not m:
        raise ValueError(f"非法 fabricate_method: {method!r}")
    return int(m.group(1))


def _load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != EXPECTED_FIELDS:
            raise ValueError(f"CSV 列不一致: {reader.fieldnames!r}")
        rows = list(reader)
    for i, row in enumerate(rows, 1):
        try:
            ext = json.loads(row["extinfo"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"第 {i} 行 extinfo 无法解析") from exc
        if not isinstance(ext, dict) or not ext.get("fabricate_method"):
            raise ValueError(f"第 {i} 行缺少 fabricate_method")
    return rows


def _balanced_selection(rows: list[dict[str, str]], ratio: float, seed: int) -> list[int]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        method = json.loads(row["extinfo"])["fabricate_method"]
        groups[method].append(idx)

    methods = sorted(groups, key=_method_num)
    if methods != [f"M{i}" for i in range(1, 24)]:
        raise ValueError(f"方法覆盖不完整: {methods}")

    target = round(len(rows) * ratio)
    base, remainder = divmod(target, len(methods))
    rng = random.Random(seed)
    selected: list[int] = []
    for pos, method in enumerate(methods):
        take = base + (1 if pos < remainder else 0)
        if len(groups[method]) < take:
            raise ValueError(f"{method} 仅 {len(groups[method])} 行，无法抽取 {take} 行")
        selected.extend(rng.sample(groups[method], take))
    return sorted(selected)


def _extract_json(raw: str) -> dict:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("返回内容不含 JSON 对象")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("返回 JSON 不是对象")
    return obj


def _validate_translation(obj: dict) -> dict:
    if set(obj) != {"prompt", "label", "false_point", "rubric"}:
        raise ValueError(f"顶层字段不符: {sorted(obj)}")
    rubric = obj.get("rubric")
    if not isinstance(rubric, dict) or set(rubric) != {"criteria", "anchors"}:
        raise ValueError("rubric 字段不符")
    anchors = rubric.get("anchors")
    if not isinstance(anchors, dict) or set(anchors) != ANCHOR_KEYS:
        raise ValueError("rubric.anchors 必须完整包含 1-5")

    strings = [obj["prompt"], obj["label"], obj["false_point"], rubric["criteria"]]
    strings.extend(anchors[k] for k in sorted(ANCHOR_KEYS))
    if any(not isinstance(v, str) or not v.strip() for v in strings):
        raise ValueError("翻译结果存在空值或非字符串")
    if any(CJK_RE.search(v) for v in strings):
        raise ValueError("翻译结果仍含中文字符")
    return obj


def _translate_one(row: dict[str, str], attempts: int) -> dict:
    ext = json.loads(row["extinfo"])
    payload = {
        "prompt": row["prompt"],
        "label": row["label"],
        "false_point": ext["false_point"],
        "rubric": ext["rubric"],
    }
    user = json.dumps(payload, ensure_ascii=False)
    last_error: Optional[Exception] = None
    for _ in range(attempts):
        try:
            raw = generate_with_system(
                SYSTEM_PROMPT,
                user,
                model="GLM-5.2",
                temperature=0.0,
                max_tokens=2200,
            )
            return _validate_translation(_extract_json(raw))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
    raise RuntimeError(f"GLM-5.2 翻译多次失败: {last_error}")


def _load_progress(path: Path) -> dict[int, dict]:
    completed: dict[int, dict] = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            completed[int(item["index"])] = _validate_translation(item["translation"])
    return completed


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPECTED_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _verify(source_rows: list[dict[str, str]], output_rows: list[dict[str, str]], selected: set[int]) -> None:
    if len(source_rows) != len(output_rows):
        raise AssertionError("输出行数改变")
    counts = Counter()
    for idx, (src, out) in enumerate(zip(source_rows, output_rows)):
        if src["num"] != out["num"]:
            raise AssertionError(f"第 {idx + 1} 行 num 改变")
        src_ext, out_ext = json.loads(src["extinfo"]), json.loads(out["extinfo"])
        method = out_ext["fabricate_method"]
        if idx not in selected:
            if src != out:
                raise AssertionError(f"未选中第 {idx + 1} 行发生变化")
            continue
        counts[method] += 1
        if out_ext.get("language") != "en":
            raise AssertionError(f"第 {idx + 1} 行 language 不是 en")
        for key in src_ext:
            if key not in {"false_point", "rubric", "language"} and src_ext[key] != out_ext.get(key):
                raise AssertionError(f"第 {idx + 1} 行 extinfo.{key} 被修改")
        translated = {
            "prompt": out["prompt"],
            "label": out["label"],
            "false_point": out_ext["false_point"],
            "rubric": out_ext["rubric"],
        }
        _validate_translation(translated)
    if sum(counts.values()) != len(selected) or max(counts.values()) - min(counts.values()) > 1:
        raise AssertionError(f"方法抽样不均衡: {dict(counts)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS)
    ap.add_argument("--ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20260811)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    source_rows = _load_rows(args.input)
    selected = _balanced_selection(source_rows, args.ratio, args.seed)
    dist = Counter(json.loads(source_rows[i]["extinfo"])["fabricate_method"] for i in selected)
    print(f"源数据 {len(source_rows)} 行；目标 {len(selected)} 行 ({len(selected) / len(source_rows):.2%})")
    print("方法分布:", " ".join(f"{m}={dist[m]}" for m in sorted(dist, key=_method_num)))
    if args.dry_run:
        return

    args.progress.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_progress(args.progress)
    completed = {i: v for i, v in completed.items() if i in set(selected)}
    pending = [i for i in selected if i not in completed]
    print(f"已完成 {len(completed)}，待翻译 {len(pending)}")

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_translate_one, source_rows[i], args.attempts): i for i in pending}
        for done, future in enumerate(as_completed(futures), 1):
            idx = futures[future]
            translation = future.result()
            with lock:
                completed[idx] = translation
                with args.progress.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"index": idx, "num": source_rows[idx]["num"],
                                        "translation": translation}, ensure_ascii=False) + "\n")
            if done % 10 == 0 or done == len(pending):
                print(f"翻译进度 {done}/{len(pending)}")

    if any(i not in completed for i in selected):
        raise RuntimeError("存在未完成翻译，不生成最终 CSV")

    output_rows = [dict(row) for row in source_rows]
    for idx in selected:
        tr = completed[idx]
        ext = json.loads(output_rows[idx]["extinfo"])
        output_rows[idx]["prompt"] = tr["prompt"]
        output_rows[idx]["label"] = tr["label"]
        ext["false_point"] = tr["false_point"]
        ext["rubric"] = tr["rubric"]
        ext["language"] = "en"
        output_rows[idx]["extinfo"] = json.dumps(ext, ensure_ascii=False)

    _verify(source_rows, output_rows, set(selected))
    _write_csv(args.output, output_rows)
    print(f"输出: {args.output}")


if __name__ == "__main__":
    main()
