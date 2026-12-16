#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENAI_BASE_URL:?Set OPENAI_BASE_URL}"
PY=${PYTHON:-python3}
CSV="data/zh_refusal/save/combined_unified_1500.csv"
FILT_CSV="data/zh_refusal/save/combined_unified_1500_filtered.csv"
TASK="combined_unified_1500"
FTASK="combined_unified_1500_filtered"
LOG=logs/eval_1500_resume_$(date +%Y%m%d_%H%M%S).log
mkdir -p logs
MODELS="Qwen3.5-122B-A10B Qwen3.5-397B-A17B Kimi-K2.5 Kimi-K2.6 Ling-3.0-Flash"
echo "[$(date)] === resume start ===" | tee -a "$LOG"

# step1: 推理 + 1x 难度 judge(逐模型 skip)
for M in $MODELS; do
  G="output/zh/refusal/$TASK/$M/generation.jsonl"
  if [ ! -s "$G" ]; then
    echo "[$(date)] inference: $M" | tee -a "$LOG"
    $PY -m tasks_zh.rubric_judge_zh --do_inference --csv "$CSV" --model "$M" --max_tokens 512 2>&1 | tee -a "$LOG"
  else echo "[$(date)] skip inference $M (gen 已存在)" | tee -a "$LOG"; fi
  J1="output/zh/refusal/$TASK/$M/eval_rubric_1x.json"
  if [ ! -s "$J1" ]; then
    echo "[$(date)] difficulty 1x judge: $M" | tee -a "$LOG"
    $PY -m tasks_zh.rubric_judge_zh --do_judge --csv "$CSV" --model "$M" --judge_model GLM-5.2 --repeats 1 --judge_temp 0.0 --eval_suffix 1x 2>&1 | tee -a "$LOG"
  else echo "[$(date)] skip 1x $M (已存在)" | tee -a "$LOG"; fi
done

# step2: 简单度过滤(全集)
if [ ! -s "$FILT_CSV" ]; then
  echo "[$(date)] === difficulty_filter(全集 d5弃60%/d4弃40%) ===" | tee -a "$LOG"
  $PY scripts_zh/difficulty_filter.py --csv "$CSV" --models "$MODELS" --drop_d5 0.6 --drop_d4 0.4 --seed 0 2>&1 | tee -a "$LOG"
else echo "[$(date)] skip difficulty_filter (filtered 已存在)" | tee -a "$LOG"; fi

"$PY" scripts_zh/export_vbench_schema.py --csv "$FILT_CSV" --out data/zh_refusal/save/Hallucination_Bench_Fake_zh.csv
