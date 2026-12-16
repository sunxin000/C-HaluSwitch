#!/usr/bin/env python3
"""检查 generation.jsonl 行数与非空回答，防止将调用失败产物送入 Judge。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--expected", required=True, type=int)
    args = parser.parse_args()

    path = Path(args.path)
    if not path.is_file():
        raise SystemExit(f"generation 不存在: {path}")
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"generation JSON 解析失败: {path}:{line_no}: {exc}")
    if len(rows) != args.expected:
        raise SystemExit(f"generation 行数错误: {path}: {len(rows)} != {args.expected}")
    empty = [index for index, row in enumerate(rows) if not str(row.get("generation", "")).strip()]
    if empty:
        raise SystemExit(f"generation 含 {len(empty)} 条空回答: {path}; 前几个索引={empty[:10]}")
    print(f"[PASS] generation 完整: {path} ({len(rows)} 条)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
