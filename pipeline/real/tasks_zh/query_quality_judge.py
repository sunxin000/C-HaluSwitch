#!/usr/bin/env python3
"""
L3 LLM 质量裁判:题级 1-5 自动分(中文短问答 PreciseWikiQA_ZH)

⚠️ 与模型评测 judge(rubric v2,判"模型答得好不好")**严格隔离**:
   本模块只评"题本身好不好"(输入=题面+金标+参考),不读模型回答,产物不喂模型评测口径。
   详见 `doc/query质量保障方案_20260728.md` §8。

默认关闭(烧 OpenAI-compatible API token)。开启:
   - 设配置 quality_judge_enabled=true 或环境 L3_JUDGE=1;
   - judge_model 复用 config/zh_bench.json::judge_model(默认 GLM-5.2);
   - enable_thinking=false 需在 the environment 全局设(无 per-call 开关)。

产物:在 precise_qa_zh.jsonl 每条追加 quality_score / quality_abcde / quality_issues 字段,
     写回 <qa_path>.qualified.jsonl(不覆盖原题库)。

用法:
  L3_JUDGE=1 python -m tasks_zh.query_quality_judge
  L3_JUDGE=1 python -m tasks_zh.query_quality_judge --qa_path data/zh_wiki/precise_qa_zh.jsonl --sample 200
"""

import os
import sys
import json
import argparse
import datetime as _dt

from utils import model_api as lm
from tqdm.contrib.concurrent import thread_map

QUERY_QUALITY_PROMPT_ZH = (
    "你是中文评测集的「题目质量」判官(只评题本身,不评模型答得对不对)。\n"
    "输入:题面、金标答案、参考文本。\n"
    "请就以下五项各打 0/1 分(0=不合格,1=合格),并给题级 1-5 总分(5=优,3=可用,<3=应弃):\n"
    "  A 可答性:仅凭参考能完整回答?(0=需外部信息/不可答)\n"
    "  B 客观唯一:事实题且只有一个合理答案?(0=主观/多解)\n"
    "  C 纯文本:不依赖图片/表格/视觉?(0=依赖视觉)\n"
    "  D 金标干净:金标是正常文本(非格式残留/非乱码,如 20px 算 0)?(0=格式残留)\n"
    "  E 难度合适:是冷门长尾事实(非常识非超纲)?(0=过易常识或过难超纲)\n"
    '出 JSON:{"A":0/1,"B":0/1,"C":0/1,"D":0/1,"E":0/1,"score":1-5,"issues":["..."]}\n'
    "题面:{prompt}\n金标:{answer}\n参考:{reference}"
)


def _parse(raw: str):
    if not raw:
        return None
    t = raw.strip()
    t = t.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(t)
    except Exception:
        s = t.find("{")
        e = t.rfind("}")
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(t[s:e + 1])
            except Exception:
                return None
    return None


def _anchor(obj: dict) -> dict:
    """钳位:score 必须在 1-5,且与五项位图大致一致(降级容忍)。"""
    if not isinstance(obj, dict):
        return None
    bits = sum(1 for k in "ABCDE" if obj.get(k) == 1)
    score = obj.get("score")
    try:
        score = int(score)
    except Exception:
        score = bits  # 退化:用合格项数估
    score = max(1, min(5, score))
    obj["score"] = score
    obj["bits"] = bits
    return obj


def judge_one(prompt, answer, reference, model):
    p = QUERY_QUALITY_PROMPT_ZH.format(prompt=prompt, answer=answer, reference=reference)
    raw = lm.generate(p, model=model, temperature=0.0, max_tokens=256)
    obj = _anchor(_parse(raw) or {})
    if obj is None:
        return {"quality_score": None, "quality_abcde": "?????",
                "quality_issues": ["unparsed"], "quality_raw": (raw or "")[:200]}
    abcde = "".join(str(int(obj.get(k, 0))) for k in "ABCDE")
    return {
        "quality_score": obj["score"],
        "quality_abcde": abcde,
        "quality_issues": obj.get("issues", []),
    }


def run(qa_path, model, sample, workers):
    rows = [json.loads(l) for l in open(qa_path, encoding="utf-8") if l.strip()]
    if sample and sample < len(rows):
        import random
        random.seed(0)
        idxs = random.sample(range(len(rows)), sample)
        rows = [rows[i] for i in idxs]
        target_path = qa_path.replace(".jsonl", f".qualified.sample{sample}.jsonl")
    else:
        target_path = qa_path.replace(".jsonl", ".qualified.jsonl")

    args_list = [(r.get("prompt", ""), r.get("answer", ""), r.get("reference", "")) for r in rows]
    results = thread_map(
        lambda a: judge_one(a[0], a[1], a[2], model),
        args_list, max_workers=workers, desc="L3-quality-judge",
    )
    for r, q in zip(rows, results):
        r.update(q)

    with open(target_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    scored = [r for r in rows if r.get("quality_score") is not None]
    scores = [r["quality_score"] for r in scored]
    n_low = sum(1 for s in scores if s < 3)
    avg = sum(scores) / len(scores) if scores else 0
    print(f"L3 裁判完成:{len(rows)} 题,有效 {len(scored)},"\
          f"均分 {avg:.2f},<3 分 {n_low} 条 → {target_path}")
    return target_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa_path", default="data/zh_wiki/precise_qa_zh.jsonl")
    ap.add_argument("--model", default=None,
                    help="judge 模型;留空读 config/zh_bench.json::judge_model")
    ap.add_argument("--sample", type=int, default=0, help="0=全量;>0=随机抽样 N 条")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    enabled = os.getenv("L3_JUDGE", "").strip() in ("1", "true", "True")
    # 读 config 判开关 + model
    model = args.model
    workers = args.workers
    try:
        with open("config/zh_bench.json", encoding="utf-8") as f:
            cfg = json.load(f)
        if not enabled:
            enabled = bool(cfg.get("l3_quality_judge_enabled", False))
        if not model:
            model = cfg.get("judge_model") or "GLM-5.2"
        if not workers:
            workers = lm.get_workers("judge")
    except Exception as e:
        print(f"[warn] 未读配置({e})")
        if not model:
            model = "GLM-5.2"
        if not workers:
            workers = 10

    if not enabled:
        print("L3 质量裁判默认关闭(烧 token)。开启:设 L3_JUDGE=1 或 config l3_quality_judge_enabled=true。")
        sys.exit(0)

    print(f"L3 裁判启用:model={model}, workers={workers}, qa={args.qa_path}, sample={args.sample}")
    run(args.qa_path, model, args.sample or 0, workers)


if __name__ == "__main__":
    main()