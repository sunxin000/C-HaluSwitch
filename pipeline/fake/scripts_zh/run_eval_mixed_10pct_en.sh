#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
EN_CSV=data/zh_refusal/save/combined_unified_1500_filtered_en109_eval.csv
EN_TASK=output/zh/refusal/combined_unified_1500_filtered_en109_eval
MODELS=(Qwen3.5-122B-A10B Qwen3.5-397B-A17B Kimi-K2.5 Kimi-K2.6 Ling-3.0-Flash hy3 Kimi-K3 DeepSeek-V4-Flash-0731 GLM-5.2)

$PY scripts_zh/mixed_language_eval.py prepare

for model in "${MODELS[@]}"; do
  gen="$EN_TASK/$model/generation.jsonl"
  eval="$EN_TASK/$model/eval_rubric_3x.json"
  if [[ "$model" == "hy3" ]] || [[ "$model" == "Ling-3.0-Flash" ]] || \
     [[ "$model" == "Kimi-K3" ]] || [[ "$model" == "DeepSeek-V4-Flash-0731" ]] || \
     [[ "$model" == "GLM-5.2" ]]; then
    inference_workers=5 llm_max_retries=5 $PY -m tasks_zh.rubric_judge_zh --do_inference \
      --csv "$EN_CSV" --model "$model" --max_tokens 1024 --retry_empty
  else
    $PY -m tasks_zh.rubric_judge_zh --do_inference \
      --csv "$EN_CSV" --model "$model" --max_tokens 1024 --retry_empty
  fi
  $PY scripts_zh/check_generation_complete.py --path "$gen" --expected 109
  if [[ ! -f "$eval" ]]; then
    $PY -m tasks_zh.rubric_judge_zh --do_judge \
      --csv "$EN_CSV" --model "$model" --judge_model GLM-5.2 \
      --repeats 3 --judge_temp 1.0 --eval_suffix 3x
  fi
done

if [[ ! -f "$EN_TASK/kimi_discrimination_full_en.json" ]]; then
  $PY scripts_zh/kimi_threelevel_judge.py --csv "$EN_CSV" --full --tag _full_en --language en
fi

$PY scripts_zh/mixed_language_eval.py merge
