# KSL-LLM-IoT

> A Raspberry Pi device that recognizes [30 Korean Sign Language words](config/settings.py) and turns them into spoken Korean sentences.
> Term project for an IoT Systems course (HUFS, Spring 2026), built by a team of two.
> We found that LSTM state carried over between TFLite inferences, and corrected the reported accuracy from [about 94% to 71.68%](docs/evaluation.md).

한국수어 [단어 30개](config/settings.py)를 알아보고, 단어를 이어 한국어 문장으로 말해 주는 장치입니다. Raspberry Pi 4B에서 돌아갑니다.

![Raspberry Pi 4B에 LCD, 부저, LED, 버튼, 웹캠, 스피커를 연결한 결선도](docs/wiring_diagram.png)

## 만든 이유와 전체 흐름

한국수어를 쓰는 사람과 수어를 모르는 사람 사이에는 통역 없이 대화하기 어려운 순간이 있습니다. 단어를 맞히는 데서 끝내지 않고, 문장과 음성까지 이어지는 작은 장치를 만들어 보려고 했습니다.

```text
카메라 → MediaPipe로 두 손 위치 추출 → LSTM(TFLite)으로 단어 분류
      → 완료 버튼 → Gemini가 문장 생성 → 스피커(한국어)와 LCD(영어)
```

손 인식과 단어 분류는 기기 안에서 합니다. 문장은 Gemini API, 음성은 Google의 gTTS를 씁니다. 인터넷이 없으면 단어를 그대로 이어 보여 주고, 음성은 기기에 설치된 엔진을 씁니다.

## 역할

Team: Lee Sung-joon · Bae Jin-gyu

- **Lee Sung-joon(팀장):** 모델 학습과 데이터 증강을 설계하고 하드웨어를 결선했습니다. 평가 코드와 기기의 추론 코드를 고쳤습니다.
- **Bae Jin-gyu:** 데이터 증강과 모델 학습을 진행했습니다.
- **함께:** 각자 정확도를 검증하고 교차 검증하던 중, 회의에서 두 수치가 다른 것을 발견했습니다. 평가 조건을 바꿔 비교하며 원인을 찾았습니다.

## 약 94%를 71.68%로 바로잡은 과정

같은 모델인데 기기용 TFLite는 [약 94%, 학습 도구인 Keras는 약 71%](docs/evaluation.md#정확도가-부풀려진-원인)로 정확도가 달랐습니다. 평가 순서와 상태 초기화 여부를 바꿔 비교해, TFLite에서 앞 동작의 LSTM 상태가 다음 동작까지 남는 것을 찾았습니다. 평가 데이터에 같은 단어가 모여 있어 이 상태가 정확도를 부풀렸습니다.

| 조건 | TFLite 정확도 |
|---|---|
| 고치기 전 | [약 94%](docs/evaluation.md#결과와-측정-조건) |
| 추론마다 상태를 초기화한 뒤 | [71.68%](docs/evaluation.md#결과와-측정-조건) |

모델의 성능을 높인 것이 아니라 잘못 잰 수치를 바로잡은 일입니다. 비교 방법과 고친 코드는 [평가 기록](docs/evaluation.md#정확도가-부풀려진-원인)에 있습니다.

## 결과와 측정 조건

| 항목 | 결과 | 조건 |
|---|---|---|
| 단어 분류 정확도 | [71.68%](docs/evaluation.md#결과와-측정-조건) | 학습에 쓰지 않은 시연자 [2명의 샘플 2,595개](docs/evaluation.md#결과와-측정-조건), 단어 [30개](config/settings.py). 샘플은 영상을 [1초 길이(30프레임)](convert_aihub.py)로 자른 것이라 영상 수와 다름 |
| 기기 실행 속도 | [약 6.4 FPS](docs/evaluation.md#속도-기록) | Raspberry Pi 4B. 목표였던 [20 FPS](docs/evaluation.md#속도-기록)에는 미치지 못함 |

![단어 30개의 혼동행렬. 대각선은 바르게 맞힌 샘플 수](docs/confusion_matrix.png)

2026년 6월의 기록입니다. 모델과 원자료가 저장소에 없어 다시 계산하지는 못했습니다.

## 설계에서 정한 것

- **학습과 기기가 같은 전처리 코드를 씁니다.** 두 손의 좌표를 [131개 값](src/feature_format.py)으로 바꾸는 코드를 한 곳에 두어, 학습할 때와 실행할 때 계산이 달라지지 않게 했습니다.
- **프레임 수 대신 시간을 맞춥니다.** 학습 영상은 [초당 30프레임](config/settings.py)인데 기기는 더 느립니다. 최근 [1초를 30칸으로](src/classifier.py) 보간해 학습 때와 같은 길이로 맞춥니다.
- **평가할 사람을 학습에서 뺍니다.** 같은 사람의 영상이 학습과 평가에 함께 들어가지 않도록 [시연자 단위로 나눕니다](model/data_split.py).
- **데이터셋과 카메라의 좌표 방향을 비교했습니다.** 같은 영상으로 확인해 [x축을 뒤집어](docs/evaluation.md#좌표-정렬-기록) 변환합니다.
- **소리와 빛으로 함께 알립니다.** 부저가 울릴 때 [LED도 켜져](src/main.py) 소리를 듣지 못해도 인식됐는지 알 수 있습니다.

## 실행

Python 3.11이 필요합니다.

### 기기 없이

카메라, API 키, 학습된 모델 없이 핵심 코드를 시험할 수 있습니다.

```bash
git clone https://github.com/andrew427dev/KSL-LLM-IoT.git
cd KSL-LLM-IoT
python3.11 -m venv .venv
source .venv/bin/activate
pip install numpy python-dotenv

python tests/test_smoke.py            # 설정과 전처리
python tests/test_classifier.py       # 실시간 분류
python tests/test_live_inference.py   # LSTM 상태 초기화
```

웹캠이 있으면 전체 흐름도 볼 수 있습니다. 모델이 없으면 항상 첫 단어 `나`를 내는 시험 모드로 돌아갑니다.

```bash
pip install -r requirements.txt
python src/main.py    # q 키로 종료
```

### 기기에서

결선, 카메라와 LCD 설정, 버튼 사용법은 [사용 설명서](USER_MANUAL.md)에 있습니다. Raspberry Pi에서도 Python 3.11 가상 환경을 씁니다. [설치 안내](USER_MANUAL.md#2-최초-설치-라즈베리파이)대로 uv로 먼저 만든 뒤, 저장소 폴더에서 실행합니다.

```bash
source .venv/bin/activate
uv pip install -r requirements-rpi.txt
[ -f .env ] || cp .env.example .env    # 이미 있으면 그대로 둠. GEMINI_API_KEY를 비우면 단어만 이어서 출력
python src/main.py
```

학습한 모델을 `model/ksl_model.tflite`에 두어야 단어를 인식합니다. 모델 파일은 저장소에 없습니다.

### 학습

AI Hub에서 데이터 이용 승인을 받아야 합니다.

```bash
python convert_aihub.py --dataset <데이터셋 경로> --exact
python model/augment.py --factor 3
python model/train.py
python model/evaluate.py
```

GPU 서버에서는 [`scripts/run_training.sh`](scripts/run_training.sh)가 이 순서를 한 번에 실행합니다.

## 시험

```bash
pip install -r requirements.txt pytest
python -m pytest tests
```

[GitHub Actions](.github/workflows/ci.yml)는 카메라와 TensorFlow가 필요 없는 시험만 돌립니다. MediaPipe와 Gemini 설정을 확인하는 시험은 위 명령으로 직접 돌려야 합니다. Gemini 시험은 가짜 클라이언트를 쓰므로 API를 부르지 않습니다.

## 한계

- 평가용 시연자가 [2명](docs/evaluation.md#결과와-측정-조건)이라 다른 사람에게서는 정확도가 다를 수 있습니다.
- 학습 중 모델을 고르는 검증 데이터는 시연자 단위로 나누지 않았습니다([`model/train.py`](model/train.py)).
- 기기의 처리 속도가 [약 6.4 FPS](docs/evaluation.md#속도-기록)라 빠른 동작은 놓칠 수 있습니다.
- [`collect_data.py`](collect_data.py)는 시간이 아니라 프레임 수로 동작을 저장합니다. 느린 기기에서 모은 데이터는 학습 데이터보다 긴 시간을 담습니다.
- picamera2로 카메라를 쓰면 빨강과 파랑이 바뀔 수 있습니다. 실제 기기에서 확인하지 못했습니다([`src/main.py`](src/main.py)).
- 모델 변환 때문에 [TensorFlow 2.15](requirements.txt)를 씁니다. 함께 설치되는 Keras 2.15에는 알려진 취약점이 있으므로, 출처를 모르는 모델 파일은 열지 않아야 합니다.
- 2027년 1월에 Gemini 모델을 [`gemini-3.5-flash-lite`](config/settings.py)로 바꿨습니다. 실제 API 호출은 확인하지 못했습니다.

## 데이터 출처와 라이선스

- 학습 데이터: [AI Hub 수어 영상](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=103). 데이터와 모델은 저장소에 넣지 않았습니다.
- 단어의 표준 동작: [국립국어원 한국수어사전](https://sldict.korean.go.kr)
- 코드: [MIT License](LICENSE)
