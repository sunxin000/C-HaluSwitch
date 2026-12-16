#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 wiki 源整篇转简体(OpenCC t2s),作为后续种子选取的简体源。

原因:原 doc_zhwiki_official_h_score.jsonl 为繁体(台湾正体 wiki 语料),reference
抽取与生题全程都要简体。原先在抽取时逐段 to_simplified,改成「源一次性转简体」后,
下游所有文本字段天然简体,抽取器无需再每段转、也避免繁简混排转换失败信号。

字段处理:
  - document / title / description  : 整串 t2s
  - categories (list)               : 逐项 t2s
  - 其余(pageid/h_score/region/source 等):原样

OpenCC 只转 CJK 字符,不影响 wiki 标记({{ }} | [[]] 等),幂等。
原文件保留不动,产新文件 <stem>.sc.jsonl。

用法:
  python scripts_zh/simplify_wiki_source.py
  python scripts_zh/simplify_wiki_source.py --workers 8
"""
import os
import sys
import json
import argparse
import time
from multiprocessing import Pool

_PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _PROJ)

from utils.opencc_util import to_simplified  # noqa: E402

# 需转简体的文本字段(其余原样)
_TEXT_FIELDS = ("document", "title", "description")


def _convert(rec: dict) -> dict:
    r = dict(rec)
    for k in _TEXT_FIELDS:
        v = r.get(k)
        if isinstance(v, str) and v:
            r[k] = to_simplified(v)
    cats = r.get("categories")
    if isinstance(cats, list):
        r["categories"] = [to_simplified(c) if isinstance(c, str) else c for c in cats]
    return r


def _process_line(line: str) -> str:
    rec = json.loads(line)
    return json.dumps(_convert(rec), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/zh_wiki/doc_zhwiki_official_h_score.jsonl")
    ap.add_argument("--output", default=None,
                    help="默认 <input> 去 .jsonl 加 .sc.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out = args.output
    if out is None:
        stem = args.input[:-6] if args.input.lower().endswith(".jsonl") else args.input
        out = stem + ".sc.jsonl"

    n = 0
    t0 = time.time()
    with open(args.input, encoding="utf-8") as fin, \
         open(out, "w", encoding="utf-8") as fout, Pool(args.workers) as p:
        for line in p.imap(_process_line, fin, chunksize=256):
            fout.write(line + "\n")
            n += 1
            if n % 50000 == 0:
                el = time.time() - t0
                print(f"[simp] {n} 篇  {n/el:.0f} 篇/s  elapsed {el:.0f}s", flush=True)
    print(f"[simp] 完成:{args.input} -> {out}  共 {n} 篇  耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()