#!/usr/bin/env python3
"""Remove GLM-5.2 semantic-consensus uncertain rows from a simplicity CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def read_consensus(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="simplicity-filtered CSV")
    parser.add_argument("--consensus", required=True, help="semantic-consensus JSONL")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-removed", type=int)
    args = parser.parse_args()

    source = Path(args.input)
    consensus_path = Path(args.consensus)
    output = Path(args.output)
    fields, rows = read_csv(source)
    consensus = read_consensus(consensus_path)

    uncertain_prompts = {
        str(row.get("prompt", "")).strip()
        for row in consensus
        if row.get("status") == "ok" and row.get("uncertain") is True
    }
    if not uncertain_prompts:
        raise ValueError(f"no uncertain rows found in {consensus_path}")
    source_prompts = [str(row.get("prompt", "")).strip() for row in rows]
    if len(source_prompts) != len(set(source_prompts)):
        raise ValueError(f"duplicate prompts in {source}")

    retained = [row for row, prompt in zip(rows, source_prompts) if prompt not in uncertain_prompts]
    removed = len(rows) - len(retained)
    if args.expected_removed is not None and removed != args.expected_removed:
        raise ValueError(f"expected to remove {args.expected_removed}, removed {removed}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(retained)
    print(f"{source}: {len(rows)} - {removed} = {len(retained)} -> {output}")


if __name__ == "__main__":
    main()
