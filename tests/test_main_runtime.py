"""
test_main_runtime.py
src/main.py의 미리보기 주소와 화면 표시 판정을 확인한다.

카메라·mediapipe·Gemini 모듈은 가짜로 바꿔 넣으므로 CI에서 실행할 수 있다.
"""
import importlib
import os
import subprocess
import sys
import types

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_main():
    """무거운 의존성 없이 src.main을 불러온다. 바꾼 모듈은 되돌린다."""
    fakes = {
        "cv2": types.ModuleType("cv2"),
        "src.hand_tracker": types.ModuleType("src.hand_tracker"),
        "src.sentence_builder": types.ModuleType("src.sentence_builder"),
    }
    fakes["src.hand_tracker"].HandTracker = object
    fakes["src.sentence_builder"].SentenceBuilder = object
    saved = {name: sys.modules.get(name) for name in (*fakes, "src.main")}
    sys.modules.pop("src.main", None)
    sys.modules.update(fakes)
    try:
        return importlib.import_module("src.main")
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def _stream_host(**overrides):
    """새 프로세스에서 설정값을 읽는다. 개발자 .env의 값은 빈 작업 폴더로 피한다."""
    env = {k: v for k, v in os.environ.items() if k != "KSL_STREAM_HOST"}
    env.update(overrides)
    code = ("import dotenv; dotenv.load_dotenv = lambda *a, **k: False; "
            "from config.settings import STREAM_HOST; print(STREAM_HOST)")
    return subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, check=True).stdout.strip()


def test_stream_host_setting():
    """기본은 이 기기에서만, 외부 공개는 환경 변수로 명시했을 때만."""
    assert _stream_host() == "127.0.0.1"
    assert _stream_host(KSL_STREAM_HOST="0.0.0.0") == "0.0.0.0"
    print("[PASS] test_stream_host_setting")


def test_stream_server_binds_configured_host():
    """host를 주지 않으면 설정값(STREAM_HOST)에 실제로 묶인다."""
    main = _load_main()
    srv = main._start_stream_server(port=0)
    try:
        assert srv.server_address[0] == main.STREAM_HOST
        if "KSL_STREAM_HOST" not in os.environ:
            assert srv.server_address[0] == "127.0.0.1"
    finally:
        srv.shutdown()
        srv.server_close()
    print("[PASS] test_stream_server_binds_configured_host")


def test_headless_detection():
    headless = _load_main()._is_headless
    assert headless({}, "darwin") is False
    assert headless({}, "win32") is False
    assert headless({}, "linux") is True
    assert headless({"DISPLAY": ":0"}, "linux") is False
    assert headless({"KSL_HEADLESS": "1"}, "darwin") is True
    assert headless({"KSL_HEADLESS": "0"}, "linux") is False
    print("[PASS] test_headless_detection")


if __name__ == "__main__":
    test_stream_host_setting()
    test_stream_server_binds_configured_host()
    test_headless_detection()
    print("\nAll tests done.")
