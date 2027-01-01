# Contributing Guide — KSL-LLM-IoT

## 브랜치 전략

```
main            — 기본 브랜치
feat/<기능명>   — 새 기능 (main에서 분기, main으로 머지)
fix/<버그명>    — 버그 수정
chore/<작업명>  — 정리, 설정, 문서
develop         — 2026년 수업 기간의 통합 브랜치. 새 작업에는 쓰지 않는다
```

**작업 흐름:**
```
feat/xxx → PR → (CI 통과, 리뷰) → main
```

## 커밋 메시지 컨벤션

```
<type>: <요약>

type 목록:
  feat     — 새 기능
  fix      — 버그 수정
  refactor — 동작 변경 없는 코드 개선
  test     — 테스트 추가/수정
  docs     — 문서/주석
  chore    — 빌드, 설정, 의존성
```

예시:
```
feat: add silence trigger to sentence_builder
fix: clear sequence buffer after successful prediction
```

## PR 규칙

- `main`에 직접 push 금지 — 반드시 PR을 통해 머지
- PR 머지 전 상대방 리뷰 1건 필수
- PR 제목은 커밋 컨벤션과 동일한 형식 사용

## 환경 설정

Python 3.11을 쓴다.

```bash
# PC (훈련/개발)
pip install -r requirements.txt

# Raspberry Pi (배포)
pip install -r requirements-rpi.txt
```

## 시험

```bash
pip install pytest
python -m pytest tests
```

CI는 numpy와 python-dotenv만 설치하고 `.github/workflows/ci.yml`에 적힌 시험만 돌린다.

## 커밋하지 않는 것

- `.env` 파일은 절대 커밋하지 않는다 (`.gitignore` 적용됨)
- 모델 파일(`.tflite`, `.keras`)도 커밋하지 않는다
