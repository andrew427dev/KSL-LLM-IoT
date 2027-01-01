"""
test_tts_output.py
온라인·오프라인 음성 엔진이 모두 실패해도 예외가 밖으로 나오지 않는지 확인한다.
"""
import os
import sys
import types

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tts_output import TTSOutput


def _run(engine_type, init):
    def broken_gtts(**_kwargs):
        raise OSError("network down")

    fakes = {name: types.ModuleType(name) for name in ("gtts", "pygame", "pyttsx3")}
    fakes["gtts"].gTTS = broken_gtts
    fakes["pygame"].mixer = types.SimpleNamespace(init=lambda: None)
    fakes["pyttsx3"].init = init
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    try:
        tts = TTSOutput()
        tts._engine_type = engine_type
        tts._speak_sync("첫 문장")
        tts._speak_sync("둘째 문장")
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def test_all_engines_failing_does_not_raise():
    def no_engine():
        raise RuntimeError("no speech engine")

    for engine_type in ("gtts", "pyttsx3"):
        _run(engine_type, no_engine)
    print("[PASS] test_all_engines_failing_does_not_raise")


def test_fallback_engine_created_once():
    """온라인 음성이 실패하면 오프라인 엔진 하나를 만들어 계속 쓴다."""
    created, spoken = [], []

    def init():
        created.append(1)
        return types.SimpleNamespace(
            setProperty=lambda *_: None, say=spoken.append, runAndWait=lambda: None)

    _run("gtts", init)
    assert len(created) == 1
    assert spoken == ["첫 문장", "둘째 문장"]
    print("[PASS] test_fallback_engine_created_once")


if __name__ == "__main__":
    test_all_engines_failing_does_not_raise()
    test_fallback_engine_created_once()
    print("\nAll tests done.")
