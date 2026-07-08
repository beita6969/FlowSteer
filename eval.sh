#!/bin/bash


MODEL_NAME="flowsteer-adapter"

python eval_only.py \
  --config config/training_interactive.yaml \
  --data data/eval/humaneval.jsonl \
  --vllm-model "$MODEL_NAME" \
  --workers 16
