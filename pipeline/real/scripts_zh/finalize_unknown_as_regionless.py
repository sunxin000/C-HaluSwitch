#!/usr/bin/env python3
"""Convert every remaining Chinese region=unknown label to regionless."""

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
    ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_uncertain_filtered.csv",
    ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_filtered.csv",
]
JSONL_PATHS = [
    ROOT / "data/zh_wiki/precise_qa_zh.subject5500.simplicity_filtered.jsonl",
    ROOT / "data/zh_wiki/precise_qa_zh.subject5500.jsonl",
]
SUMMARY = ROOT / "output/zh/precise_qa_subject5500/region_unknown_to_regionless.summary.json"
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def backup(path: Path) -> Path:
    target = path.with_name(f"{path.name}.pre_unknown_to_regionless_{STAMP}.bak")
    shutil.copy2(path, target)
    return target


def atomic_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def update_csv(path: Path) -> tuple[int, Path]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    changed = 0
    for row in rows:
        if row.get("region") == "unknown":
            row["region"] = "regionless"
            changed += 1
    bak = backup(path)
    atomic_csv(path, fields, rows)
    return changed, bak


def update_jsonl(path: Path) -> tuple[int, Path]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    changed = 0
    for row in rows:
        if row.get("region") == "unknown":
            row["region"] = "regionless"
            changed += 1
    bak = backup(path)
    atomic_jsonl(path, rows)
    return changed, bak


def main() -> None:
    changed = {}
    backups = []
    for path in CSV_PATHS:
        count, bak = update_csv(path)
        changed[str(path.relative_to(ROOT))] = count
        backups.append(str(bak.relative_to(ROOT)))
    for path in JSONL_PATHS:
        count, bak = update_jsonl(path)
        changed[str(path.relative_to(ROOT))] = count
        backups.append(str(bak.relative_to(ROOT)))
    summary = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "rule": "remaining region=unknown -> regionless",
        "changed": changed,
        "backups": backups,
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
