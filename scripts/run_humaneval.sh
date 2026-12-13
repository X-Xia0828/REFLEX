#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-inclusionAI/LLaDA-MoE-7B-A1B-Instruct}"
GPU_ID="${GPU_ID:-0}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/humaneval/${RUN_ID}}"
BATCH_SIZE="${BATCH_SIZE:-1}"

mkdir -p "${OUTPUT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

python -m reflex.lm_eval_adapter \
  --model reflex_lladamoe \
  --model_args "model_path=${MODEL_PATH},gen_length=512,block_length=32,threshold=0.9,runtime_json=${OUTPUT_DIR}/runtime.json" \
  --tasks humaneval \
  --num_fewshot 0 \
  --batch_size "${BATCH_SIZE}" \
  --confirm_run_unsafe_code \
  --log_samples \
  --output_path "${OUTPUT_DIR}"

SAMPLES_FILE="$(
  find "${OUTPUT_DIR}" -type f -name 'samples_humaneval_*.jsonl' ! -name '*.cleaned.jsonl' \
    | sort | tail -n 1
)"
if [[ -z "${SAMPLES_FILE}" ]]; then
  echo "HumanEval samples JSONL was not found under ${OUTPUT_DIR}." >&2
  exit 1
fi
python -m reflex.postprocess_humaneval "${SAMPLES_FILE}"
