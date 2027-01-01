"""
test_sentence_builder.py
Gemini 호출의 모델 이름과 인자를 가짜 클라이언트로 확인한다.

실제 API는 부르지 않는다. google-genai 설치 환경 전용이라 CI에서는 실행하지 않는다.
"""
import os
import sys
import time
import types as pytypes

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.sentence_builder as sb


class FakeClient:
    calls = []

    def __init__(self, api_key):
        assert api_key == "test-key"
        self.models = self

    def generate_content(self, model, contents, config):
        FakeClient.calls.append((model, contents, config))
        if len(FakeClient.calls) == 1:
            text = "정중|저는 배가 고픕니다.|I am hungry.\n친근|나 배고파.|I'm hungry."
        else:
            text = "저는 지금 배가 고픕니다.\nI am hungry now."
        return pytypes.SimpleNamespace(text=text)


def _wait_sentence(builder):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        sentence = builder.poll_sentence()
        if sentence:
            # 워커가 다음 요청을 받을 수 있게 될 때까지 기다린다
            while builder._inflight and time.monotonic() < deadline:
                time.sleep(0.01)
            return sentence
        time.sleep(0.01)
    raise AssertionError("5초 안에 문장이 나오지 않았다")


def _check_call(call):
    model, contents, config = call
    assert model == "gemini-3.5-flash-lite"
    assert contents == "수화 단어: [나, 배고프다]"
    sent = config.model_dump(exclude_none=True)
    assert "temperature" not in sent
    assert "thinking_budget" not in sent["thinking_config"]
    assert config.thinking_config.thinking_level.value == "MINIMAL"


def test_gemini_model_and_config():
    """문장 생성과 다시 생성 두 경로 모두 새 모델과 인자를 쓴다."""
    saved = (sb.GEMINI_API_KEY, sb.genai.Client, sb.SENTENCE_PERSONA)
    sb.GEMINI_API_KEY, sb.genai.Client = "test-key", FakeClient
    sb.SENTENCE_PERSONA = "정중"
    FakeClient.calls = []
    try:
        builder = sb.SentenceBuilder()
        builder.add_word("나")
        builder.add_word("배고프다")
        assert builder.trigger_sentence()
        assert _wait_sentence(builder) == ("저는 배가 고픕니다.", "I am hungry.")
        assert builder.reroll_current()
        assert _wait_sentence(builder) == ("저는 지금 배가 고픕니다.", "I am hungry now.")
    finally:
        sb.GEMINI_API_KEY, sb.genai.Client, sb.SENTENCE_PERSONA = saved
    assert len(FakeClient.calls) == 2
    for call in FakeClient.calls:
        _check_call(call)
    print("[PASS] test_gemini_model_and_config")


if __name__ == "__main__":
    test_gemini_model_and_config()
    print("\nAll tests done.")
