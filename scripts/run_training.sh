#!/usr/bin/env bash
# 서버 원커맨드 학습 파이프라인 — 서버의 저장소 디렉터리에서 실행한다.
#   bash scripts/run_training.sh <dataset_root> [stride] [angles...]
# 예:
#   bash scripts/run_training.sh /mnt/data/ksl/aihub_full   # 전체 각도, stride 15
#   bash scripts/run_training.sh /mnt/data/ksl/aihub_full 10 F D  # 정면+위, stride 10
# 어휘 오버라이드(파이프라인 검증 등): KSL_LABELS_OVERRIDE="단어1,단어2" 환경변수.
# 산출물: /mnt/data/ksl/ksl-artifacts/ (ksl_model.tflite, holdout.json, confusion_matrix.png, 로그)
set -euo pipefail

DATASET="${1:?usage: run_training.sh <dataset_root> [stride] [angles...]}"
STRIDE="${2:-15}"
shift $(( $# > 2 ? 2 : $# )) || true
ANGLES=("$@")

VENV="${VENV:-/mnt/data/ksl/ksl-venv}"
PY="$VENV/bin/python"
ART="${ART:-/mnt/data/ksl/ksl-artifacts}"
mkdir -p "$ART"
STARTED="$ART/.training_started"
touch "$STARTED"   # 이번 실행에서 새로 만든 파일인지 가리는 기준
made_now() { [ -n "$(find "$1" -newer "$STARTED" 2>/dev/null)" ]; }

# 학습에 사용된 코드 버전을 로그에 남긴다 — 체인 pull 무음 실패
# 같은 사고에서 어떤 코드로 학습됐는지 역추적하는 근거.
echo "=== 코드 버전: $(git -c safe.directory="$PWD" log --oneline -1 2>/dev/null || echo 'git 정보 없음') ==="

echo "=== [1/5] 매칭 스캔 ==="
"$PY" convert_aihub.py --dataset "$DATASET" --scan --exact 2>&1 | tee "$ART/scan.log"

echo "=== [2/5] 키포인트 → CSV 변환 (stride=$STRIDE) ==="
# rm 가드 (PR #9 리뷰 #7): 데이터셋 경로에 키포인트가 없으면 기존
# 변환 데이터를 지우기 전에 중단한다.
# maxdepth 6: 실측 레이아웃은 라벨링데이터/REAL/WORD/<시연자>/NIA_SL_WORD* (깊이 5).
# find -print -quit 사용 — `find | grep -q`는 pipefail에서 grep이 파이프를 먼저
# 닫으면 find가 SIGPIPE(141)로 실패해 매치가 있어도 오탐 중단한다 (2026-06-11 실측).
if [ -z "$(find "$DATASET" -maxdepth 6 -type d -name "NIA_SL_WORD*" -print -quit 2>/dev/null)" ]; then
    echo "ERROR: '$DATASET' 하위에 NIA_SL_WORD* 키포인트 디렉터리가 없다 —" >&2
    echo "       데이터셋 경로 오류로 판단, 기존 변환 데이터 보존을 위해 중단한다." >&2
    exit 1
fi
# 변환본(<디렉터리명>__wNN.csv, 구버전 aihub_NNNN.csv)만 지운다.
# collect_data.py로 직접 모은 파일(NNNN.csv)은 남겨 함께 학습한다.
if [ -d data/landmarks ]; then
    # 끝의 /는 data/landmarks가 심볼릭 링크일 때도 그 안을 찾게 한다.
    find data/landmarks/ -type f \( -name '*__w[0-9]*.csv' -o -name 'aihub_*.csv' \) -delete
fi
rm -rf data/augmented
if [ ${#ANGLES[@]} -gt 0 ]; then
    "$PY" convert_aihub.py --dataset "$DATASET" --stride "$STRIDE" --exact --angles "${ANGLES[@]}"
else
    "$PY" convert_aihub.py --dataset "$DATASET" --stride "$STRIDE" --exact
fi

echo "=== [3/5] 증강 (factor 3) ==="
"$PY" model/augment.py --factor 3

echo "=== [4/5] LSTM 학습 ==="
"$PY" model/train.py 2>&1 | tee "$ART/train.log"

if ! made_now model/ksl_model.tflite; then
    echo "ERROR: 새 모델이 만들어지지 않았다 — $ART/train.log를 확인한다." >&2
    exit 1
fi

echo "=== [5/5] 평가 ==="
"$PY" model/evaluate.py 2>&1 | tee "$ART/evaluate.log"

cp model/ksl_model.tflite "$ART/"
if made_now model/holdout.json; then
    cp model/holdout.json "$ART/"
else
    rm -f "$ART/holdout.json"   # 이전 실행의 분할 기록이 새 모델과 섞이지 않게 한다
    echo "(holdout.json 없음 — 시연자 수가 부족해 랜덤 분할로 평가함)"
fi
cp model/confusion_matrix.png "$ART/" 2>/dev/null || true
cp model/best_model.keras "$ART/" 2>/dev/null || true

echo
echo "=== 완료. 산출물: $ART ==="
ls -la "$ART"
