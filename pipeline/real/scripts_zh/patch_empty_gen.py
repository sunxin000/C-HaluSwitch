#!/usr/bin/env python3
"""补跑空回答(inference 失败返回空的行) - HalluLens 中文 Bench

OpenAI-compatible API 端点偶发不稳(如 Kimi-K2.6),批量推理可能部分调用返回空→generation.jsonl 留空行。
本脚本读某模型的 generation.jsonl,只对空回答行重试推理(低并发、多轮),直到几乎无空,
写回 generation.jsonl。之后单独跑 --do_eval 出最终结果。

入口:
  python scripts_zh/patch_empty_gen.py --model Kimi-K2.6 --workers 4 --rounds 5
"""
import os, sys, json, argparse
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
os.environ.setdefault("enable_thinking", "false")
from utils import model_api as lm
from tqdm.contrib.concurrent import thread_map


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--workers", type=int, default=4, help="补跑并发(端点不稳时调低)")
    p.add_argument("--rounds", type=int, default=5, help="最多补跑轮数")
    p.add_argument("--base", default=os.path.join(_REPO, "output", "zh", "precise_qa"))
    args = p.parse_args()

    gen_path = os.path.join(args.base, args.model, "generation.jsonl")
    rows = [json.loads(l) for l in open(gen_path, encoding="utf-8") if l.strip()]
    print(f"[patch] {args.model}: 读 {len(rows)} 行, 空回答 {sum(1 for r in rows if not (r.get('generation') or '').strip())}")

    for rnd in range(1, args.rounds + 1):
        empties = [i for i, r in enumerate(rows) if not (r.get("generation") or "").strip()]
        if not empties:
            break
        prompts = [rows[i]["prompt"] for i in empties]
        print(f"[patch] 第{rnd}轮: 补跑 {len(empties)} 空 (并发{args.workers})")
        resps = thread_map(
            lambda p: lm.generate(p, model=args.model, temperature=0.0, max_tokens=1024),
            prompts, max_workers=args.workers, desc=f"patch-r{rnd}",
        )
        filled = 0
        for idx, resp in zip(empties, resps):
            if resp and resp.strip():
                rows[idx]["generation"] = resp
                filled += 1
        still = sum(1 for r in rows if not (r.get("generation") or "").strip())
        print(f"[patch] 第{rnd}轮补回 {filled}, 仍空 {still}")
        if still == 0:
            break

    with open(gen_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    final_empty = sum(1 for r in rows if not (r.get("generation") or "").strip())
    print(f"[patch] 完成: 写回 {len(rows)} 行, 最终空回答 {final_empty}")
    if final_empty:
        print(f"[patch] ⚠️ 仍有 {final_empty} 空回答(端点持续不稳),可增大 --rounds 或稍后重试")


if __name__ == "__main__":
    main()
