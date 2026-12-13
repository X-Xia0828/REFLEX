#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-inclusionAI/LLaDA-MoE-7B-A1B-Instruct}"
GPU_ID="${GPU_ID:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/minerva_math500}"
BATCH_SIZE="${BATCH_SIZE:-1}"

mkdir -p "${OUTPUT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_DATASETS_TRUST_REMOTE_CODE=true
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

python -m reflex.lm_eval_adapter \
  --model reflex_lladamoe \
  --model_args "model_path=${MODEL_PATH},gen_length=512,block_length=32,threshold=0.9,runtime_json=${OUTPUT_DIR}/runtime.json" \
  --tasks minerva_math500 \
  --num_fewshot 4 \
  --batch_size "${BATCH_SIZE}" \
  --output_path "${OUTPUT_DIR}"
