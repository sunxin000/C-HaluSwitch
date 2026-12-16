#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把现有 bench JSONL 直接转成 v1 extinfo CSV(num/prompt/label/extinfo)。

默认:4657 题 data/zh_wiki/precise_qa_zh.subject5500.qc.jsonl
     → data/zh_wiki/precise_qa_zh.subject5500.qc.v1.csv

字段映射 / 类别两级化见 utils.bench_extinfo_csv。
"""
import os
import sys
import json
import argparse

_PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _PROJ)

from utils.bench_extinfo_csv import write_v1_with_easyread, read_v1_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/zh_wiki/precise_qa_zh.subject5500.qc.jsonl",
                    help="输入 bench JSONL(默认 4657 题的 subject5500.qc)")
    ap.add_argument("--output", default=None,
                    help="输出 v1 CSV(默认:<input> 去 .jsonl 换 .v1.csv)")
    args = ap.parse_args()

    inp = args.input
    out = args.output
    if out is None:
        stem = inp[:-6] if inp.lower().endswith(".jsonl") else inp + ""
        out = stem + ".v1.csv"

    rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
    if not rows:
        print(f"[convert] 输入为空: {inp}"); sys.exit(1)

    _, easy_out = write_v1_with_easyread(rows, out)
    print(f"[convert] {inp}({len(rows)} 题) -> {out}")
    print(f"[convert] easyread: {easy_out}")

    # 抽样校验:读回首行 extinfo
    back = read_v1_csv(out)
    print(f"[convert] 读回 {len(back)} 行;首行字段:")
    r = back[0]
    print(f"  num={r.get('num')}  prompt={r.get('prompt','')[:40]}...")
    print(f"  tag_A2(L1)={r.get('tag_A2')}  tag_A3(L2)={r.get('tag_A3')}  "
          f"h_score_cat={r.get('h_score_cat')}  region={r.get('region')}  pageid={r.get('pageid')}")

    # 往返一致性快检(prompt/answer/h_score_cat/tag_A3/region/pageid 全等)
    fields = ["prompt", "answer", "h_score_cat", "tag_A3", "region", "pageid"]
    bad = 0
    for a, b in zip(rows, back):
        if any(a.get(f) != b.get(f) for f in fields):
            bad += 1
            if bad <= 3:
                print(f"  [差异] num≈{b.get('num')} " +
                      ", ".join(f"{f}:{a.get(f)}→{b.get(f)}" for f in fields if a.get(f) != b.get(f)))
    print(f"[convert] 往返一致性:{len(rows)-bad}/{len(rows)} 行字段全等{'' if bad==0 else f'  ⚠️{bad} 行有差异'}")


if __name__ == "__main__":
    main()