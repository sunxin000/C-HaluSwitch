#!/usr/bin/env python3
"""
可断点续跑的单模型推理(中文短问答)

用法场景:Ling-3.0-Flash 走 alt-key 限速(~40RPM),单次 ~50min,
若被会话中断杀掉,do_inference(末尾才写盘)会全丢。本脚本:
  - 每个 prompt 推理完即追加写 generation.jsonl(带锁,防并发交错)
  - 重跑时先加载已有 generation.jsonl,按 prompt 跳过已完成的,只补未完成
  - 多次 kill 也能收敛到完整 1987 行;完整后再 do_eval

用法:
  python scripts_zh/infer_resumable.py --model Ling-3.0-Flash --max_tokens 1024
  完成后:python -m tasks_zh.precise_qa_zh --do_eval --model Ling-3.0-Flash --judge_model GLM-5.2
"""

import os
import sys
import json
import argparse
import threading

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from utils import model_api as lm
from utils import secondary
from tqdm.contrib.concurrent import thread_map

QA_PATH = "data/zh_wiki/precise_qa_zh.jsonl"
OUT_BASE = "output/zh/precise_qa"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--qa_path", default=QA_PATH)
    ap.add_argument("--gen_path", default=None)
    ap.add_argument(
        "--client", choices=("auto", "main", "alt"), default="auto",
        help="接口池选择；auto 按 alt_key_models 配置判断",
    )
    ap.add_argument("--workers", type=int, default=0, help="并发数；0 表示使用接口池默认值")
    args = ap.parse_args()

    model_name = args.model.split("/")[-1]
    gen_path = args.gen_path or os.path.join(OUT_BASE, model_name, "generation.jsonl")
    os.makedirs(os.path.dirname(gen_path), exist_ok=True)

    from utils.bench_extinfo_csv import load_bench
    qa_rows = load_bench(args.qa_path)   # 自动判型:.v1.csv / .csv(extinfo) 或 .jsonl
    # 加载已完成的(prompt → row,便于跳过)
    done = {}
    if os.path.isfile(gen_path):
        with open(gen_path, encoding="utf-8") as f:
            for l in f:
                l = l.strip()
                if l:
                    r = json.loads(l)
                    done[r.get("prompt", "")] = r
    todo = [r for r in qa_rows if r.get("prompt", "") not in done]
    print(f"[infer-resumable] {args.model}: 共 {len(qa_rows)} 题,已完成 {len(done)},待推理 {len(todo)}")

    if not todo:
        print("[infer-resumable] 全部已完成。可直接跑 --do_eval。")
        return

    # 选客户端:Ling-3.0-Flash 等走 alt-key,余走 OpenAI-compatible API
    is_alt = (
        args.client == "alt"
        or (args.client == "auto" and args.model in set(getattr(secondary, "ALT_KEY_MODELS", [])))
    )
    if is_alt:
        _gen = lambda p: secondary.altchat_generate(p, model=args.model, temperature=0.0, max_tokens=args.max_tokens)
        _workers = args.workers or secondary.altchat_get_workers()
        print(f"[infer-resumable] → {args.model} 走 alt-key 网关(workers={_workers})")
    else:
        _gen = lambda p: lm.generate(p, model=args.model, temperature=0.0, max_tokens=args.max_tokens)
        _workers = args.workers or lm.get_workers("inference")

    write_lock = threading.Lock()
    out_f = open(gen_path, "a", encoding="utf-8")

    def _do_one(row):
        resp = _gen(row["prompt"]) or ""
        out_row = dict(row); out_row["generation"] = resp
        line = json.dumps(out_row, ensure_ascii=False) + "\n"
        with write_lock:
            out_f.write(line); out_f.flush()
        return resp

    try:
        thread_map(_do_one, todo, max_workers=_workers, desc=f"infer[{args.model}]")
    finally:
        out_f.close()

    # 校核完整性
    final = sum(1 for _ in open(gen_path, encoding="utf-8"))
    print(f"[infer-resumable] 完成。generation.jsonl 现 {final} 行(目标 {len(qa_rows)})")
    if final < len(qa_rows):
        print("[infer-resumable] ⚠️ 仍有缺失,重跑本脚本即可续跑补齐")
    else:
        print(f"[infer-resumable] ✅ 完整。可跑: python -m tasks_zh.precise_qa_zh --do_eval --model {model_name} --judge_model GLM-5.2")


if __name__ == "__main__":
    main()
