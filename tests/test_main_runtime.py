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


def _run_with_host(code, host):
    """KSL_STREAM_HOST를 host로 두고(None이면 지정 안 함) 새 프로세스에서 code를 돌린다.

    개발자의 .env가 결과에 섞이지 않도록 load_dotenv를 아무 일도 안 하게 바꾼다.
    """
    env = {k: v for k, v in os.environ.items() if k != "KSL_STREAM_HOST"}
    if host is not None:
        env["KSL_STREAM_HOST"] = host
    code = "import dotenv; dotenv.load_dotenv = lambda *a, **k: False\n" + code
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env,
                         capture_output=True, text=True, check=True).stdout
    return out.splitlines()[-1]


def test_stream_host_setting():
    """외부 공개는 환경 변수로 명시했을 때만."""
    code = "from config.settings import STREAM_HOST; print(STREAM_HOST)"
    assert _run_with_host(code, "0.0.0.0") == "0.0.0.0"
    assert _run_with_host(code, " 0.0.0.0 ") == "0.0.0.0"
    print("[PASS] test_stream_host_setting")


def test_stream_server_binds_local_by_default():
    """지정하지 않거나 빈 값, 공백이면 서버가 실제로 127.0.0.1에 묶인다."""
    code = """
import sys
sys.path.insert(0, "tests")
import test_main_runtime
srv = test_main_runtime._load_main()._start_stream_server(port=0)
print(srv.server_address[0])
srv.shutdown()
srv.server_close()
"""
    for host in (None, "", "   "):
        bound = _run_with_host(code, host)
        assert bound == "127.0.0.1", f"KSL_STREAM_HOST={host!r} → {bound}"
    print("[PASS] test_stream_server_binds_local_by_default")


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
    test_stream_server_binds_local_by_default()
    test_headless_detection()
    print("\nAll tests done.")
