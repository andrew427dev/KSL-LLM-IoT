# KSL-LLM-IoT 사용 설명서

> 실시간 한국 수어(KSL) → LLM 자연어 → 음성/LCD 출력 시스템
> 대상 사용자: 라즈베리파이 4B 위에 본 시스템을 직접 설치·운용하는 사람
> 최종 갱신: 2027-01-02

---

## 0. 한눈에 보기

```
[카메라] ─► MediaPipe Hands ─► LSTM(TFLite) ─► 단어 버퍼
                                                    │
                                                    ▼
                                        [완료 버튼] 또는 "완료" 수어
                                                    │
                                                    ▼
                                         Gemini 3.5 Flash-Lite
                                                    │
                                          ┌─────────┴─────────┐
                                          ▼                   ▼
                                    [I2C LCD 20x4]        [TTS 스피커]
```

- **인식 단위**: 30프레임(약 1초) 시퀀스 → 한 단어
- **문장화 트리거**: **완료 버튼**(GPIO5) 또는 단어 "완료" 수행 (침묵 자동완료는 기본 비활성 `SILENCE_TRIGGER_SEC=0` — 초기화 버튼과 충돌 방지)
- **문체 선택**: 버튼 2개 — 정중·친근 (비프 1/2회로 확인). 친근은 반말체
- **초기화(undo) 버튼**(GPIO6): 단어 입력 중에는 마지막 단어 1개 제거(비프 짧게 3회), 문장 출력 후에는 현재 문체 문장만 다시 생성(비프 길게 1회)
- **신호음·LED**: 단어 인식 시 부저+LED **짧게 1회**, 문장 완료/재생 시 **길게 1회**(페르소나 전환은 1/2회). LED는 부저와 동기 점멸 — 농인 사용자를 위한 시각 신호
- **라이브 프리뷰**(선택): `KSL_STREAM=1`로 실행하면 브라우저에서 인식 화면(카메라+랜드마크+버퍼)을 볼 수 있다(헤드리스에서도 동작). 기본은 실행한 기기에서만 `http://127.0.0.1:8080/`으로 열린다. 다른 기기에서 보려면 `KSL_STREAM_HOST=0.0.0.0`을 함께 지정하고 `http://<RPi_IP>:8080/`을 연다. 인증이 없어 같은 네트워크의 누구나 영상을 볼 수 있다

---

## 1. 준비물

### 1.1 하드웨어

| 부품 | 사양 | 비고 |
|------|------|------|
| Raspberry Pi 4B | RAM 4GB 이상 | OS: Raspberry Pi OS (Bookworm/Trixie, 64-bit aarch64) |
| 카메라 | USB 웹캠 **또는** Pi Camera v1/v2 (CSI) | 자동 감지(`src/main.py:CameraReader`) |
| I2C LCD | 20×4, 주소 `0x27` 기본 | `LCD_I2C_ADDRESS` 환경변수로 변경 가능 |
| 부저 | Active 부저 | GPIO17(BCM) 기본 — `BUZZER_PIN` |
| 상태 LED | LED + 저항(220~330Ω) | GPIO22(BCM) 기본 — `LED_PIN`. 부저와 동기 점멸(농인 시각 피드백). 핀(물리 15)+저항 → LED(+), LED(−) → GND(물리 25, SPI0 SCLK 아래) |
| 푸시 버튼 ×4 | 모멘터리 택트 스위치 | 문장 완료 GPIO5(물리 29) / 초기화·undo GPIO6(31) / 정중 GPIO13(33) / 친근 GPIO19(35). 각 버튼은 핀과 GND(물리 6) 사이 연결 — 내부 풀업, 외부 저항 불필요 |
| 스피커 | USB-오디오형: USB만 · 증폭(3.5mm)형: 3.5mm(오디오)+USB/외부(전원) | TTS 출력용 |
| microSD | 32GB 이상 (Class 10) | OS + 모델 + 데이터 |
| 전원 | 5V/3A USB-C | 카메라+스피커 동시 사용 시 필수 |

> 결선도: [`docs/wiring_diagram.png`](docs/wiring_diagram.png)
> (`docs/generate_wiring_diagram.py`로 재생성 가능)

결선 (GPIO는 BCM 번호):

| 신호 | GPIO | 물리 핀 | 연결할 곳 |
|------|------|---------|-----------|
| 5V | — | 2 | LCD VCC |
| GND | — | 6 | LCD GND, 부저(−), 버튼 공통 |
| SDA | 2 | 3 | LCD SDA |
| SCL | 3 | 5 | LCD SCL |
| 부저 | 17 | 11 | 부저(+) |
| LED | 22 | 15 | 저항(220~330Ω) → LED(+) |
| LED GND | — | 25 | LED(−) |
| 완료 버튼 | 5 | 29 | 버튼 한쪽 |
| 초기화 버튼 | 6 | 31 | 버튼 한쪽 |
| 정중 버튼 | 13 | 33 | 버튼 한쪽 |
| 친근 버튼 | 19 | 35 | 버튼 한쪽 |
| 카메라 | — | USB | 웹캠 |
| 오디오 | — | 3.5mm 잭, USB | 스피커 음성, 전원 |

### 1.2 소프트웨어

- Python **3.11**
- `requirements.txt` (개발/학습용 PC)
- `requirements-rpi.txt` (라즈베리파이 실시간 추론용)
- **Gemini API Key** (Google AI Studio에서 발급)
- I2C 활성화: `sudo raspi-config` → Interface Options → I2C → Enable

---

## 2. 최초 설치 (라즈베리파이)

```bash
# 1) 저장소 클론 (배포 경로: ~/Desktop/KSL-LLM-IoT)
cd ~/Desktop
git clone https://github.com/andrew427dev/KSL-LLM-IoT.git
cd KSL-LLM-IoT

# 2) 가상환경 (uv + Python 3.11)
#    RPi OS Trixie 기본 Python은 3.13이며 mediapipe aarch64 휠이 없어 venv 생성이 실패한다.
#    반드시 uv로 Python 3.11 가상환경을 만든다 (시스템 Python은 그대로 둔다).
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv venv --python 3.11
source .venv/bin/activate

# 3) 의존성 (RPi에서는 RPi 전용 파일 사용)
uv pip install -r requirements-rpi.txt

# 4) 환경변수 파일 생성 (이미 있으면 그대로 둔다)
[ -f .env ] || cp .env.example .env
nano .env       # GEMINI_API_KEY 등 채우기

# 5) 학습된 모델 배치
#    PC에서 학습한 model/ksl_model.tflite 를 그대로 같은 경로에 복사
```

### 2.1 `.env` 항목

| 키 | 의미 | 기본값 |
|----|------|--------|
| `GEMINI_API_KEY` | Gemini API 키. 비우면 문장 대신 단어만 이어서 출력 | (비움) |
| `MODEL_PATH` | TFLite 모델 경로 | `model/ksl_model.tflite` |
| `CONFIDENCE_THRESHOLD` | 단어 확정 임계 신뢰도 (0~1) | `0.85` |
| `SEQUENCE_LENGTH` | 시퀀스 프레임 수 | `30` |
| `SILENCE_TRIGGER_SEC` | 무동작 자동 문장화(초). `0` = 비활성(완료 버튼 전용) — 초기화(undo) 버튼과 충돌 방지를 위해 기본 비활성 | `0` |
| `DUPLICATE_FILTER_SEC` | 같은 단어 재인식 차단 창(초) | `3.0` |
| `LCD_I2C_ADDRESS` | LCD 주소 | `0x27` |
| `BUZZER_PIN` | 부저 GPIO(BCM) | `17` |
| `LED_PIN` | 상태 LED GPIO(BCM) — 부저 동기 점멸 | `22` |
| `BUTTON_COMPLETE_PIN` | 문장 완료 버튼 GPIO(BCM) | `5` |
| `BUTTON_UNDO_PIN` | 초기화(undo) 버튼 GPIO(BCM) — 마지막 단어 제거 / 문장 후 재생성 | `6` |
| `BUTTON_PERSONA_POLITE_PIN` | 정중 문체 버튼 GPIO(BCM) | `13` |
| `BUTTON_PERSONA_FRIENDLY_PIN` | 친근 문체 버튼 GPIO(BCM) | `19` |
| `BUTTON_DEBOUNCE_MS` | 버튼 디바운스(ms) | `300` |
| `CAMERA_INDEX` | OpenCV 카메라 인덱스 | `0` |
| `HANDEDNESS_SCORE_THRESHOLD` | 좌/우 손 판별 신뢰도 임계값 (미달 시 위치 기반 배정) | `0.7` |
| `NO_HAND_RESET_FRAMES` | 연속 미검출 시 인식 버퍼 초기화 프레임 수 | `10` |
| `KSL_LABELS_OVERRIDE` | (학습 실험 전용) 단어 목록 대체 — 운용 시 비움 | (비움) |
| `SENTENCE_PERSONA` | 문장 생성 문체 — `정중`/`친근` | `정중` |
| `MP_MODEL_COMPLEXITY` | 손 검출 모델 — `0` 빠름, `1` 정밀 | `0` |
| `KSL_HEADLESS` | `1` 창 없이 실행, `0` 창 표시. 지정하지 않으면 리눅스는 `DISPLAY`로 판단하고 macOS·Windows는 창을 띄운다 | (지정 안 함) |
| `KSL_STREAM` | 영상 미리보기. `1`이면 8080 포트, 다른 숫자면 그 포트 | (꺼짐) |
| `KSL_STREAM_HOST` | 미리보기를 열 주소. `0.0.0.0`이면 같은 네트워크에 공개. 비우면 기본값 | `127.0.0.1` |

> LCD 주소가 불명확한 경우 `i2cdetect -y 1`로 I2C 버스 상의 장치를 확인한다.

---

## 3. 일상 사용 — "수어로 말하기"

### 3.1 시스템 시작

```bash
cd ~/Desktop/KSL-LLM-IoT
source .venv/bin/activate
python src/main.py
```

부팅 후 LCD에 다음이 표시되면 준비 완료입니다.
```
KSL-LLM-IoT Ready
Show your sign...
```

### 3.2 동작 순서

1. 카메라 정면에 손이 보이도록 위치합니다.
2. 등록된 30개 수어 단어 중 하나를 **약 1초간** 수행합니다.
3. 인식 시 **부저음 + LED 점멸(짧게 1회)** + LCD에 단어와 신뢰도가 표시됩니다. LED는 부저와 동기되어 소리를 못 들어도 인식 여부를 눈으로 확인할 수 있습니다.
4. 단어를 이어서 수행하면 버퍼에 누적됩니다. 같은 단어는 3초(`DUPLICATE_FILTER_SEC`) 이내 재인식이 무시된다 — 동일 단어를 연속 입력하려면 3초 이상 간격을 둔다.
5. **완료 버튼**(GPIO5)을 누르면 Gemini가 자연어 문장을 만들어 LCD/스피커로 출력한다(부저+LED **길게 1회** — 단어 인식음과 구분). "완료" 수어도 동일하게 동작한다. 한 번의 호출로 정중·친근 두 문체를 동시에 생성해 캐시하므로, **문체 전환 후 완료 버튼을 다시 누르면 추가 호출 없이 캐시된 문장을 즉시 재생한다**(다시 듣기·문체 전환 모두 0회 호출). 침묵 자동완료는 기본 비활성이다(`SILENCE_TRIGGER_SEC=0`, 필요 시 `.env`에서 초 단위로 활성화).
6. **초기화(undo) 버튼**(GPIO6): 단어를 입력하는 중에 누르면 **마지막 단어 1개를 버퍼에서 제거**한다(오인식 복구, 부저 짧게 3회, LCD 버퍼 즉시 갱신). 문장이 출력된 뒤(버퍼가 빈 상태)에 누르면 **의미가 다르게 나온 현재 문체 문장만 다시 생성**한다(부저 길게 1회 — 해당 문체 캐시만 갱신).
7. **출력 분리**: 음성(TTS)은 한국어 문장, LCD·화면 표시는 영어다 — 문자형 LCD(HD44780)는 한글을 렌더링하지 못한다. 인식 단어도 LCD에는 영어 라벨(예: 배고프다→hungry)로 표시된다. 한 줄(20칸)을 넘는 긴 영어 문장은 LCD에서 좌로 흐르는 전광판(marquee) 방식으로 표시된다.
8. **문체 버튼** 2개로 출력 문체를 즉시 전환한다 — 정중(비프 1회) / 친근(비프 2회, 반말체). 비프 횟수로 화면을 보지 않아도 적용 문체를 확인할 수 있고, LCD 첫 줄에 현재 문체(`Style: Polite`/`Friendly`)가 표시된다. 시작 문체는 `.env` `SENTENCE_PERSONA`. 모니터 연결(GUI) 모드에서는 `SPACE` 키 = 완료, `p` 키 = 문체 순환, `z` 키 = 초기화(undo).

### 3.3 등록 단어 (총 30개)

| 분류 | 단어 |
|------|------|
| 인칭·응답 | 나, 당신, 좋다, 싫다, 맞다 |
| 동사 | 가다, 오다, 서다, 자다, 주다 |
| 상태 | 배고프다, 목마르다, 아프다, 피곤하다, 춥다, 덥다, 슬프다, 화나다 |
| 감정·의사소통 | 행복, 감사, 부탁, 돕다 |
| 생활 명사 | 밥, 병원, 의사, 엄마, 가족, 친구, 얼마 |
| 시스템 | **완료**(전송 트리거) |

단어 목록은 AI Hub 수어 영상 데이터셋의 사전 표제어와 일치한다 (2026-06-10 개정).

> 각 단어의 표준 동작은 [국립국어원 한국수어사전](https://sldict.korean.go.kr) 에서 검색해 참고한다.

### 3.4 종료

- 디버그 창(`KSL-LLM-IoT`)이 떠 있는 상태에서 **`q`** 키
- 또는 터미널에서 `Ctrl+C`

---

## 4. 데이터 수집 (개발자 모드)

> 새 단어를 추가하거나 인식 정확도를 올리려면 본인 데이터를 수집해 재학습합니다.

```bash
# config/settings.py 의 KSL_LABELS 에 단어가 등록되어 있어야 함
python collect_data.py --word 나 --samples 100
```

조작:
- **SPACE** : 수집 시작/정지 토글
- **q** : 종료

- 시퀀스 길이는 `SEQUENCE_LENGTH`(기본 30프레임) 단위로 자동 저장됩니다.
- 알려진 문제: 시간이 아니라 프레임 수로 저장한다. 30 FPS보다 느린 기기에서는 1초보다 긴 동작이 한 샘플이 되어 학습 데이터와 어긋난다.
- 저장 위치: `data/landmarks/<단어>/0000.csv`, `0001.csv`, ...
- 이어찍기 지원: 숫자 이름 파일 중 가장 큰 번호의 다음 번호부터 저장합니다. AI Hub 변환본은 번호에 영향을 주지 않으며, 이미 있는 파일은 덮어쓰지 않습니다.

### 4.1 데이터 수집 기준

- 단어당 100 샘플 이상 수집 (`SEQUENCE_LENGTH=30` 기준 30프레임 × 100 = 3,000프레임).
- 조명·각도·배경 조건을 변경하며 수집 (모델 일반화에 필요).
- 카메라와의 거리: 40~80 cm (Pi Camera v1 640×480 기준 손이 프레임 내 적정 크기로 잡히는 범위).

---

## 5. 모델 학습 & 배포

```bash
# 1) (선택) 증강 — 원본 1개당 3개 생성
python model/augment.py --factor 3

# 2) LSTM 학습
python model/train.py

# 3) (선택) 평가 — 정확도·혼동 행렬·추론 지연
python model/evaluate.py

# 4) 산출물: model/ksl_model.tflite
#    → 라즈베리파이의 같은 경로에 복사 (전송 방법은 §5.1 참고)
```

학습 → 평가 → 배포 흐름은 **PC(또는 GPU 서버)에서 학습**, **RPi에서 추론**이 원칙입니다.

학습 로그의 `Test Accuracy`는 학습에 사용되지 않은 시연자(held-out)의 원본 데이터 기준 수치다 — 새 사용자에 대한 일반화 성능을 나타낸다. `model/evaluate.py`는 학습이 기록한 `model/holdout.json`의 동일 집합만 평가하며, 이 파일이 없으면 학습 데이터가 포함된 전수 평가로 동작하므로 수치가 실제보다 높게 나온다 (로그에 경고 출력).

---

### 5.1 PC ↔ 라즈베리파이 파일 전송 수단

PuTTY 설치 시 같은 디렉터리(`C:\Program Files\PuTTY\`)에 `pscp.exe`(scp 클라이언트)와 `psftp.exe`(sftp 클라이언트)가 함께 설치된다. 별도 설치 없이 호출 가능하다. GUI 환경에서는 별도로 WinSCP를 설치해 사용할 수 있다.

본 프로젝트에서 전송 대상이 되는 파일은 다음과 같다.

| 방향 | 파일 |
|------|------|
| PC → RPi | `src/*.py`, `config/settings.py`, `model/ksl_model.tflite`, `.env` |
| RPi → PC | `data/landmarks/<단어>/*.csv` (학습용 회수) |

#### ① 라즈베리파이 IP 확인

RPi에서:
```bash
hostname -I            # 아래의 <RPi_IP>에 넣을 값
```

#### ② pscp — 단발 명령으로 전송

Windows PowerShell 또는 cmd에서 실행한다 (PuTTY 창이 아니다).

```cmd
:: 단일 파일 (PC → RPi)
pscp "<저장소 경로>\src\main.py" <사용자>@<RPi_IP>:/home/<사용자>/Desktop/KSL-LLM-IoT/src/main.py

:: 디렉터리 재귀 (-r)
pscp -r "<저장소 경로>\src" <사용자>@<RPi_IP>:/home/<사용자>/Desktop/KSL-LLM-IoT/

:: 학습 모델 (PC → RPi)
pscp "<저장소 경로>\model\ksl_model.tflite" <사용자>@<RPi_IP>:/home/<사용자>/Desktop/KSL-LLM-IoT/model/

:: 역방향 (RPi → PC)
pscp -r <사용자>@<RPi_IP>:/home/<사용자>/Desktop/KSL-LLM-IoT/data/landmarks "<저장소 경로>\data\"
```

PATH에 pscp가 없을 경우 풀경로 호출:
```cmd
"C:\Program Files\PuTTY\pscp.exe" <원본> <대상>
```

#### ③ psftp — 대화형 세션으로 여러 파일 전송

```cmd
psftp <사용자>@<RPi_IP>
```

```
psftp> cd /home/<사용자>/Desktop/KSL-LLM-IoT/src
psftp> lcd <저장소 경로>\src
psftp> put main.py
psftp> put hand_tracker.py classifier.py
psftp> get ../data/landmarks/나/0000.csv
psftp> quit
```

#### ④ WinSCP — GUI 클라이언트

[WinSCP](https://winscp.net) 설치 후 첫 실행 시 PuTTY 저장 세션을 가져온다. 두 패널(PC / RPi) 사이 파일을 드래그 앤 드롭으로 전송한다.

#### ⑤ 공개키 인증 (비밀번호 입력 생략)

PC에서 SSH 키 쌍을 PuTTY 포맷(`.ppk`) 또는 OpenSSH 포맷으로 생성하고 공개키를 RPi `~/.ssh/authorized_keys`에 등록한다. 등록 후 `pscp`/`psftp`/PuTTY가 비밀번호 입력 없이 접속한다. 자동화 스크립트에서 사용한다.

#### ⑥ git을 통한 전송

PC에서 `git push` → RPi에서 `git pull`로 소스 파일을 동기화한다. 단 `.gitignore`에 포함된 `data/`, `model/*.tflite`, `.env`는 git으로 전송되지 않으므로 ②~④ 방식과 병행한다.

#### ⑦ PuTTY 한글 인코딩 설정

PuTTY → Window → Translation → "Remote character set"을 `UTF-8`로 설정하면 콘솔에 한글이 정상 표시된다 (`?덈뀞` → `안녕`).

---

## 6. 문제 해결 (Troubleshooting)

| 증상 | 원인 후보 | 대응 |
|------|-----------|------|
| `No camera available (all backends failed)` | OpenCV/rpicam-vid/picamera2 셋 다 실패 | `rpicam-hello --timeout 2000`로 OS 단 카메라 확인 → 결선·`config.txt`의 `camera_auto_detect=1` 점검 |
| `rpicam-vid backend skipped` | 5초 안에 첫 YUV 프레임 못 받음 | 다른 프로세스가 카메라 점유 중인지 확인(`pgrep -a rpicam`), 다른 카메라 앱 종료 후 재실행 |
| 콘솔에 한글이 `?덈뀞` 처럼 깨짐 | PuTTY 인코딩 미설정 | PuTTY → Window → Translation → Remote character set = **UTF-8** |
| LCD에 아무것도 안 뜸 | I2C 비활성화 / 주소 다름 | `sudo raspi-config`로 I2C ON, `i2cdetect -y 1` |
| `RPi.GPIO not available` 메시지 | 비-RPi 환경에서 실행 중 | 정상 — PC 개발 시 부저·버튼 비활성, GUI 키(`SPACE`/`p`)로 대체 |
| 버튼을 눌러도 반응 없음 | 배선이 GND 아닌 3.3V/5V에 연결됨 / 핀 번호 불일치 | 버튼은 GPIO핀↔GND 연결(눌림=LOW). `.env`의 `BUTTON_*_PIN`(BCM)과 실제 배선 일치 확인 |
| 버튼 1회 눌렀는데 여러 번 동작 | 스위치 채터링 | `BUTTON_DEBOUNCE_MS` 증가 (기본 300) |
| 스피커에서 재생과 무관하게 "툭툭"·웅웅 잡음 | 증폭 스피커가 RPi USB 5V의 부하 리플을 증폭 (전원 리플, 실측 확인) | 스피커 USB 전원을 RPi가 아닌 **별도 충전기/보조배터리**에 연결. 배경 "쉬-" 잡음은 `config.txt`의 `audio_pwm_mode=2`, `disable_audio_dither=1`로 완화 |
| 단어 인식이 자꾸 틀림 | 학습 데이터 부족/편향 | 본인 환경에서 추가 데이터 수집 → 재학습 |
| 시작 직후 `모델 shape 불일치` 오류로 종료 | 구버전 모델 파일 또는 단어 목록(`KSL_LABELS`)이 다른 모델 | 최신 `model/ksl_model.tflite`를 재배포(§5.1) 하거나 현재 단어 목록으로 재학습 |
| Gemini 응답 없음 | API 키 미설정 / 쿼터 초과 | `.env`의 `GEMINI_API_KEY` 확인, 네트워크 점검 |
| TTS 무음 | 스피커 라우팅 | `raspi-config` → System Options → Audio |
| FPS가 낮음 | 해상도 과대 | `.env`의 `CAMERA_WIDTH/HEIGHT` 낮추기 |
| 같은 단어가 연속 들어감 | 정상 — 3초 중복 필터 | `.env`의 `DUPLICATE_FILTER_SEC` 조정 |

---

## 7. 평가 지표

측정 조건은 [`docs/evaluation.md`](docs/evaluation.md)에 있다.

| 항목 | 목표 | 결과 |
|------|------|------|
| 단어 인식 정확도 | ≥ 85% | 71.68% |
| RPi 4B 추론 FPS | ≥ 20 FPS | 약 6.4 FPS |
| Gemini 응답 지연 | ≤ 2 초 | 재지 않음 |
| 종단(end-to-end) 지연 | ≤ 4 초 | 재지 않음 |

---

## 8. 안전·주의사항

- 카메라 영상의 손 인식과 단어 분류는 기기 안에서 처리합니다. 밖으로 나가는 것은 다음 세 가지입니다.
  - **인식한 단어**: 문장을 만들 때 Gemini API로 보냅니다. `GEMINI_API_KEY`를 비우면 보내지 않습니다.
  - **만든 문장**: 음성으로 바꿀 때 Google의 gTTS로 보냅니다. `TTS_OFFLINE_MODE=true`면 보내지 않습니다.
  - **카메라 영상**: 기본으로는 나가지 않습니다. `KSL_STREAM`과 `KSL_STREAM_HOST=0.0.0.0`을 함께 켜면 같은 네트워크의 누구나 인증 없이 볼 수 있습니다.
- API 키(`GEMINI_API_KEY`)는 절대 깃에 커밋하지 않습니다 — `.env`는 `.gitignore` 적용 대상입니다.
- 부저/LCD 결선 작업 시 RPi 전원을 차단한 상태에서 진행한다.

---

## 9. 변경 이력

| 날짜 | 내용 |
|------|------|
| 2027-01-02 | **영상 미리보기가 기본으로 실행한 기기에서만 열림** — 다른 기기에서 보려면 `KSL_STREAM_HOST=0.0.0.0` 지정(§0). Gemini 모델을 `gemini-3.5-flash-lite`로 교체 — `google-genai` 1.56.0 이상으로 다시 설치(§2). macOS·Windows에서 `DISPLAY` 없이도 창 표시(§2.1). 외부로 보내는 정보 설명 정정(§8). 데이터 수집 번호를 파일 개수가 아니라 가장 큰 번호 다음으로 정해 덮어쓰기 방지(§4) |
| 2026-06-21 | **버튼 재배치 + 초기화(undo) 버튼 추가**: 완료5 / **초기화6** / 정중13 / 친근19 (간단 문체 삭제 — 문체 2개로, §1.1·§2.1·§3.2). 초기화 버튼은 단어 입력 중=마지막 단어 제거, 문장 후=현재 문체 재생성(§3.2). **친근 문체를 반말체로 변경**. **침묵 자동완료 기본 비활성**(`SILENCE_TRIGGER_SEC=0`, undo 충돌 방지). **문체 전환·완료 재누름은 캐시 재생(추가 호출 0회)** — 완료 시 두 문체를 1회 호출로 동시 생성. LCD: 첫 줄에 현재 문체 표시, 긴 문장 전광판 스크롤. **라이브 프리뷰** `KSL_STREAM=1`(브라우저 `http://<RPi_IP>:8080/`, §0) |
| 2026-06-21 | **상태 LED 추가**(GPIO22, `LED_PIN`) — 부저와 동기 점멸하는 시각 피드백(농인 접근성, §1.1 결선). **문장 완료/재생 시 부저+LED 길게 1회**(단어 인식음과 구분). **완료 버튼 재누름(버퍼 빈 상태) = 마지막 문장 다시 재생**(§3.2) |
| 2026-06-19 | 결선도(§1.1) 갱신 — 증폭 스피커는 **USB(전원)+3.5mm(오디오) 둘 다 연결**해야 동작(USB만/3.5mm만으로는 무음, 실측 확인). 부저 라벨 겹침·버튼 공통 GND 선 표기 보정 |
| 2026-06-18 | 무동작 자동 문장화 기본값 `SILENCE_TRIGGER_SEC=3.0`으로 변경(§2.1·§3.2) — 완료 버튼과 병행(침묵 자동 발화). 버튼 전용을 원하면 `.env`에서 `0`. RPi 설치 절차를 `uv venv --python 3.11` 기준으로 통일(§2) |
| 2026-06-12 | 결선도 갱신(§1.1) — 카메라를 USB 웹캠 기준으로 표기, 버튼 GND를 물리 6으로 정정(실측) |
| 2026-06-12 | 중복 인식 필터 1.5→3.0초, `.env` `DUPLICATE_FILTER_SEC`로 조정 가능(§2.1·§3.2) — 동작 유지 시 같은 단어 반복 누적 방지 |
| 2026-06-11 | 학습 `Test Accuracy`가 held-out 시연자 기준으로 변경(§5) — 일반화 성능 지표. 구버전·단어 불일치 모델은 시작 시 `모델 shape 불일치` 오류로 즉시 종료(§6) |
| 2026-06-10 | 출력 분리 — 음성은 한국어, LCD·화면은 영어(LCD 한글 미지원). 인식 단어 영어 라벨 표 적용 |
| 2026-06-10 | 물리 버튼 4개 도입 (§1.1 결선) — 문장 완료 버튼이 기본 트리거가 되고 무동작 자동 문장화(`SILENCE_TRIGGER_SEC`)는 기본 비활성. 문체 버튼 3개(비프 1/2/3회 피드백) 추가 |
| 2026-06-10 | 문장 생성 문체(페르소나) 기능 추가 — `.env` `SENTENCE_PERSONA`=정중/친근/간단, GUI 모드 `p` 키 순환 (§2.1, §3.2) |
| 2026-06-10 | 등록 단어 30개 전면 개정 (§3.3) — AI Hub 데이터셋 표제어 기준. 기존 단어 중 17개 유지, 13개 교체. **이전 단어로 학습된 모델·수집 데이터와 호환되지 않음** |
| 2026-06-10 | 입력 포맷을 131차원(양손 + 손 크기 정규화 + 손목간 벡터 + presence flag)으로 전환 — **기존 .tflite 모델·수집 CSV는 재학습/재수집 필요**. AI Hub 데이터셋 변환(`convert_aihub.py`)이 동일 포맷으로 출력. `.env` 키 3개 추가(아래 §2.1) |
| 2026-05-14 | Gemini SDK를 `google-genai`로 마이그레이션 (`google-generativeai`는 EOL). 메인 인식 루프 블로킹 제거 — `SentenceBuilder`의 Gemini 호출, LCD I2C 쓰기, 부저 펄스를 모두 워커 스레드로 분리. 인식 직후 카메라 정지 시간이 사라짐 |
| 2026-05-14 | `rpicam-vid` 서브프로세스 카메라 백엔드 추가 — Pi Camera v1/v2를 venv에서 잡지 못하던 문제 해소. SSH/PuTTY용 헤드리스 모드(`KSL_HEADLESS=1`) 도입. PuTTY 파일 전송 가이드(§5.1) 추가 |
| 2026-05-14 | 초기 작성 — 30단어, Gemini 2.5 Flash, 카메라 자동감지 반영 |

---

## 10. 도움말 / 참고

- 개발자용 빌드·구조 설명 : [`README.md`](README.md)
- 기여 가이드 : [`CONTRIBUTING.md`](CONTRIBUTING.md)
- 결선도 : [`docs/wiring_diagram.png`](docs/wiring_diagram.png)
- 팀: 이성준 · 배진규 — HUFS IoT Systems 2026 봄
