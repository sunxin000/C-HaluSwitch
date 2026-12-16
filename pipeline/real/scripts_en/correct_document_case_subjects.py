#!/usr/bin/env python3
"""Apply audited subject corrections for cases used in the precise report."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import shutil
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CSV_PATHS = [
    ROOT / "data/wiki_data/precise_qa_en.simplicity_uncertain_filtered.csv",
    ROOT / "data/wiki_data/precise_qa_en.simplicity_filtered.csv",
]
JSONL_PATHS = [
    ROOT / "data/wiki_data/precise_qa_en.simplicity_filtered.jsonl",
    ROOT / "data/wiki_data/precise_qa_en.jsonl",
]
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
SUMMARY = ROOT / "output/en/precise_qa_en/document_case_subject_corrections.summary.json"

CORRECTIONS = {
    (
        "How many larval stages does Borocera cajani have?",
        "five",
    ): ("N1 Natural Science", "Natural Science", "Biology"),
    (
        "What type of organic compounds does abiogenesis propose life arose from?",
        "simple organic compounds",
    ): ("N1 Natural Science", "Natural Science", "Biology"),
}


def backup(path: Path) -> Path:
    target = path.with_name(f"{path.name}.pre_case_subject_fix_{STAMP}.bak")
    shutil.copy2(path, target)
    return target


def update_extinfo(raw: str, a2: str, a3: str) -> str:
    if not raw:
        return raw
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    risk = obj.setdefault("risk_type", {})
    risk["L1"] = a2
    risk["L2"] = a3
    return json.dumps(obj, ensure_ascii=False)


def apply_fields(row: dict, answer_field: str) -> bool:
    key = (str(row.get("prompt", "")).strip(), str(row.get(answer_field, "")).strip())
    if key not in CORRECTIONS:
        return False
    a1, a2, a3 = CORRECTIONS[key]
    row["tag_A1"], row["tag_A2"], row["tag_A3"] = a1, a2, a3
    if "extinfo" in row:
        row["extinfo"] = update_extinfo(row.get("extinfo", ""), a2, a3)
    return True


def update_csv(path: Path) -> tuple[int, Path]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    changed = sum(apply_fields(row, "label") for row in rows)
    bak = backup(path)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return changed, bak


def update_jsonl(path: Path) -> tuple[int, Path]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    changed = sum(apply_fields(row, "answer") for row in rows)
    bak = backup(path)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return changed, bak


def main() -> None:
    changed, backups = {}, []
    for path in CSV_PATHS:
        count, bak = update_csv(path)
        changed[str(path.relative_to(ROOT))] = count
        backups.append(str(bak.relative_to(ROOT)))
    for path in JSONL_PATHS:
        count, bak = update_jsonl(path)
        changed[str(path.relative_to(ROOT))] = count
        backups.append(str(bak.relative_to(ROOT)))
    if any(count != len(CORRECTIONS) for count in changed.values()):
        raise RuntimeError(f"not every correction matched each artifact: {changed}")
    summary = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "corrections": len(CORRECTIONS),
        "changed": changed,
        "backups": backups,
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
