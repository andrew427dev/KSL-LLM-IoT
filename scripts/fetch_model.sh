#!/usr/bin/env bash
# 서버 학습 산출물(.tflite, 평가 결과)을 PC로 회수한다 — PC(WSL)에서 실행.
#   bash scripts/fetch_model.sh [local_dir]
# 접속 정보는 환경 변수 KSL_GPU_HOST, KSL_GPU_PORT로 넣는다.
set -euo pipefail

LOCAL_DIR="${1:-model}"
HOST="${KSL_GPU_HOST:?KSL_GPU_HOST를 설정하세요 (예: user@gpu.example.com)}"
PORT="${KSL_GPU_PORT:?KSL_GPU_PORT를 설정하세요 (예: 22)}"

mkdir -p "$LOCAL_DIR"
scp -P "$PORT" \
    "$HOST:/mnt/data/ksl/ksl-artifacts/ksl_model.tflite" \
    "$HOST:/mnt/data/ksl/ksl-artifacts/confusion_matrix.png" \
    "$HOST:/mnt/data/ksl/ksl-artifacts/train.log" \
    "$HOST:/mnt/data/ksl/ksl-artifacts/evaluate.log" \
    "$LOCAL_DIR/"

echo "[Fetch] 완료 → $LOCAL_DIR"
ls -la "$LOCAL_DIR" | grep -E "tflite|png|log"
