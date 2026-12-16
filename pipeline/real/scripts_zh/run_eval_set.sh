#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

: "${QA_PATH:?set QA_PATH to a v1 CSV or JSONL}"
: "${OUTPUT_BASE:?set OUTPUT_BASE}"
LANGUAGE=${LANGUAGE:-zh}
PY=${PYTHON:-python3}
DEFAULT_MODELS="Kimi-K3 Kimi-K2.6 Kimi-K2.5 DeepSeek-V4-Flash-0731 GLM-5.2 Hy3 Qwen3.5-397B-A17B Qwen3.5-122B-A10B Ling-3.0-Flash"
read -r -a MODELS <<< "${MODELS:-$DEFAULT_MODELS}"

export enable_thinking=false
export disable_thinking_mode=none

for model in "${MODELS[@]}"; do
  model_dir="$OUTPUT_BASE/$model"
  generation="$model_dir/generation.jsonl"
  eval_one="$model_dir/eval_results.json"
  eval_three="$model_dir/eval_results_3runs.json"
  mkdir -p "$model_dir"
  echo "[eval/$LANGUAGE] $model"

  if [[ ! -s "$generation" || "${FORCE_EVAL:-0}" == "1" ]]; then
    "$PY" scripts_zh/infer_resumable.py \
      --model "$model" --qa_path "$QA_PATH" --gen_path "$generation" --max_tokens 1024
    "$PY" scripts_zh/patch_empty_gen.py --model "$model" --base "$OUTPUT_BASE" --workers 4 --rounds 8
  fi
  if [[ ! -s "$eval_one" || "${FORCE_EVAL:-0}" == "1" ]]; then
    "$PY" -m tasks_zh.precise_qa_zh \
      --do_eval --model "$model" --judge_model GLM-5.2 \
      --judge_language "$LANGUAGE" --judge_temperature 0 --judge_repeats 1 \
      --qa_path "$QA_PATH" --output_base "$OUTPUT_BASE"
    "$PY" scripts_zh/patch_unparsed_eval.py \
      --eval "$eval_one" --language "$LANGUAGE" --judge-model GLM-5.2
  fi
  if [[ ! -s "$eval_three" || "${FORCE_EVAL:-0}" == "1" ]]; then
    "$PY" scripts_zh/repeat_judge_stability.py \
      --language "$LANGUAGE" --base_dir "$OUTPUT_BASE" --models "$model" \
      --judge_model GLM-5.2 --temperature 1.0
  fi
done
