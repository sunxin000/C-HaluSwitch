#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
PY=${PYTHON:-python3}
STAGE=${1:-help}
mkdir -p work logs data/zh_wiki data/wiki_data output/zh/precise_qa_subject5500 output/en/precise_qa_en
FIVE_MODELS="Kimi-K2.6 Kimi-K2.5 Qwen3.5-397B-A17B Qwen3.5-122B-A10B Ling-3.0-Flash"

require_remote_config() {
  : "${OPENAI_BASE_URL:?Set OPENAI_BASE_URL}"
  [[ "${ALLOW_REMOTE:-0}" == "1" ]] || {
    echo "远程阶段会产生模型调用；请显式设置 ALLOW_REMOTE=1" >&2
    exit 2
  }
}

case "$STAGE" in
  generate)
    require_remote_config
    "$PY" scripts_zh/generate_subject_qa.py \
      --seeds data/zh_wiki/seeds_200000.jsonl \
      --output work/precise_qa_zh.subject5500.raw.jsonl \
      --target 5500 --max_q_len 100 --enforce_normal --overshoot 2.0
    "$PY" scripts_en/generate_subject_qa_en.py \
      --seeds data/wiki_data/seeds_en.jsonl \
      --output work/precise_qa_en.raw.jsonl \
      --target 1000 --max_q_len 120 --overshoot 2.0
    ;;
  split-qc)
    require_remote_config
    "$PY" scripts_zh/query_qc_split.py \
      --input work/precise_qa_zh.subject5500.raw.jsonl \
      --output data/zh_wiki/precise_qa_zh.subject5500.jsonl \
      --dropped work/precise_qa_zh.subject5500.qc_dropped.jsonl
    cp data/zh_wiki/precise_qa_zh.subject5500.jsonl data/zh_wiki/precise_qa_zh.subject5500.qc.jsonl
    "$PY" scripts_zh/convert_bench_to_v1_csv.py \
      --input data/zh_wiki/precise_qa_zh.subject5500.qc.jsonl \
      --output data/zh_wiki/precise_qa_zh.subject5500.qc.v1.csv
    "$PY" scripts_en/query_qc_en.py \
      --input work/precise_qa_en.raw.jsonl \
      --output data/wiki_data/precise_qa_en.jsonl \
      --dropped work/precise_qa_en.qc_dropped.jsonl
    cp data/wiki_data/precise_qa_en.jsonl data/wiki_data/precise_qa_en.qc.jsonl
    "$PY" scripts_zh/convert_bench_to_v1_csv.py \
      --input data/wiki_data/precise_qa_en.qc.jsonl \
      --output data/wiki_data/precise_qa_en.qc.v1.csv
    ;;
  five-model-eval)
    require_remote_config
    QA_PATH=data/zh_wiki/precise_qa_zh.subject5500.qc.v1.csv \
      OUTPUT_BASE=output/rebuilt_prefilter/zh LANGUAGE=zh MODELS="$FIVE_MODELS" \
      bash scripts_zh/run_eval_set.sh
    QA_PATH=data/wiki_data/precise_qa_en.qc.v1.csv \
      OUTPUT_BASE=output/rebuilt_prefilter/en LANGUAGE=en MODELS="$FIVE_MODELS" \
      bash scripts_zh/run_eval_set.sh
    ;;
  simplicity)
    mkdir -p output/rebuilt_prefilter/zh output/rebuilt_prefilter/en
    "$PY" scripts_zh/build_simplicity_filtered_set.py \
      --qa data/zh_wiki/precise_qa_zh.subject5500.jsonl \
      --full_csv data/zh_wiki/precise_qa_zh.subject5500.qc.v1.csv \
      --eval_base output/rebuilt_prefilter/zh \
      --output_prefix data/zh_wiki/precise_qa_zh.subject5500 --language zh
    "$PY" scripts_zh/build_simplicity_filtered_set.py \
      --qa data/wiki_data/precise_qa_en.jsonl \
      --full_csv data/wiki_data/precise_qa_en.qc.v1.csv \
      --eval_base output/rebuilt_prefilter/en \
      --output_prefix data/wiki_data/precise_qa_en --language en
    ;;
  knowledge-filter)
    require_remote_config
    "$PY" scripts_zh/judge_low_score_semantic_consensus.py \
      --input data/zh_wiki/precise_qa_zh.subject5500.all_models_score_le2.csv \
      --output output/zh/precise_qa_subject5500/low_score_semantic_consensus_glm52.jsonl \
      --language zh
    "$PY" scripts_zh/judge_low_score_semantic_consensus.py \
      --input data/wiki_data/precise_qa_en.all_models_score_le2.csv \
      --output output/en/precise_qa_en/low_score_semantic_consensus_glm52.jsonl \
      --language en
    "$PY" scripts_zh/apply_uncertainty_filter.py \
      --input data/zh_wiki/precise_qa_zh.subject5500.simplicity_filtered.csv \
      --consensus output/zh/precise_qa_subject5500/low_score_semantic_consensus_glm52.jsonl \
      --output data/zh_wiki/precise_qa_zh.subject5500.simplicity_uncertain_filtered.csv
    "$PY" scripts_zh/apply_uncertainty_filter.py \
      --input data/wiki_data/precise_qa_en.simplicity_filtered.csv \
      --consensus output/en/precise_qa_en/low_score_semantic_consensus_glm52.jsonl \
      --output data/wiki_data/precise_qa_en.simplicity_uncertain_filtered.csv
    ;;
  subject-validation)
    require_remote_config
    "$PY" scripts_zh/validate_filtered_subjects_glm52.py --lang both
    "$PY" scripts_zh/validate_filtered_subjects_glm52.py --lang both --confirm-changes
    "$PY" scripts_zh/validate_filtered_subjects_glm52.py --lang both --apply
    ;;
  nine-model-eval)
    require_remote_config
    QA_PATH=data/zh_wiki/precise_qa_zh.subject5500.simplicity_uncertain_filtered.csv \
      OUTPUT_BASE=output/rebuilt_4930/zh LANGUAGE=zh bash scripts_zh/run_eval_set.sh
    QA_PATH=data/wiki_data/precise_qa_en.simplicity_uncertain_filtered.csv \
      OUTPUT_BASE=output/rebuilt_4930/en LANGUAGE=en bash scripts_zh/run_eval_set.sh
    ;;
  finalize)
    "$PY" scripts_zh/apply_human_qc.py
    ;;
  *)
    echo "Usage: $0 {generate|split-qc|five-model-eval|simplicity|knowledge-filter|subject-validation|nine-model-eval|finalize}" >&2
    exit 2
    ;;
esac
