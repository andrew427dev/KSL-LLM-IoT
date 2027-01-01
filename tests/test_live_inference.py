"""
test_live_inference.py
실시간 추론 경로가 창마다 LSTM 상태를 초기화하는지 확인하는 회귀 시험.

배경: TFLite는 invoke() 사이에 LSTM 상태를 지우지 않는다. 초기화를 빠뜨리면
앞 동작의 상태가 다음 예측에 섞인다 (docs/evaluation.md). 분류기와
tools/diagnose_live.py 두 경로를 상태가 남는 가짜 인터프리터로 검사한다.

카메라·mediapipe·tflite가 필요 없어 CI에서 실행한다.
"""
import contextlib
import io
import os
import sys
import types

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    FEATURE_DIM, KSL_LABELS, PRESENCE_FLAG_START, SEQUENCE_LENGTH,
)
import src.classifier as classifier_module
from src.classifier import KSLClassifier

CARRIED_STATE = 99.0


class StatefulInterpreter:
    """초기화하지 않으면 앞 추론의 흔적이 남는 가짜 TFLite 인터프리터."""

    def __init__(self):
        self.state = CARRIED_STATE
        self.states_at_invoke = []

    def reset_all_variables(self):
        self.state = 0.0

    def set_tensor(self, _index, value):
        assert value.shape == (1, SEQUENCE_LENGTH, FEATURE_DIM)

    def invoke(self):
        self.states_at_invoke.append(self.state)
        self.state = CARRIED_STATE

    def get_tensor(self, _index):
        out = np.zeros((1, len(KSL_LABELS)), dtype=np.float32)
        # 상태가 남아 있으면 엉뚱한 단어(1번), 초기화했으면 0번을 낸다.
        out[0, 1 if self.states_at_invoke[-1] else 0] = 0.99
        return out


def _live_classifier():
    clf = KSLClassifier()
    clf._dummy = False
    clf.interpreter = StatefulInterpreter()
    clf.input_details = [{"index": 0}]
    clf.output_details = [{"index": 0}]
    return clf


def _hand_vector():
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    vec[PRESENCE_FLAG_START] = 1.0
    return vec


def test_predict_resets_state():
    """실시간 분류기: 앞 추론의 상태가 남아 있어도 결과가 흔들리지 않는다."""
    clf = _live_classifier()
    for start in (100.0, 200.0):
        for i in range(12):
            clf.add_frame(_hand_vector(), now=start + i / 10)
        result = clf.predict(now=start + 1.1)
        assert result is not None and result[0] == KSL_LABELS[0], result
        clf.reset_recognition()
    assert clf.interpreter.states_at_invoke == [0.0, 0.0]
    print("[PASS] test_predict_resets_state")


@contextlib.contextmanager
def _patched_modules(**modules):
    names = {name.replace("__", "."): mod for name, mod in modules.items()}
    saved = {name: sys.modules.get(name) for name in names}
    sys.modules.update(names)
    try:
        yield
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def test_diagnose_live_resets_state():
    """진단 도구: main()을 가짜 카메라로 돌려 모든 추론 전에 초기화하는지 본다."""
    clock = {"t": 1000.0}
    fake_time = types.SimpleNamespace(time=lambda: clock["t"],
                                      monotonic=lambda: clock["t"])

    class Camera:
        def __init__(self, _index):
            pass

        def read(self):
            clock["t"] += 0.1
            return True, np.zeros((4, 4, 3), dtype=np.uint8)

        def release(self):
            pass

    class Tracker:
        def extract_landmarks(self, _frame):
            return _hand_vector()

        def release(self):
            pass

    cv2 = types.ModuleType("cv2")
    cv2.VideoCapture = Camera
    cv2.flip = lambda frame, _code: frame
    tracker_module = types.ModuleType("src.hand_tracker")
    tracker_module.HandTracker = Tracker

    clf = _live_classifier()
    saved = (sys.argv, classifier_module.time, os.environ.pop("DISPLAY", None))
    with _patched_modules(cv2=cv2, src__hand_tracker=tracker_module):
        sys.modules.pop("tools.diagnose_live", None)
        import tools.diagnose_live as diagnose
        diagnose.time = fake_time
        diagnose.KSLClassifier = lambda: clf
        classifier_module.time = fake_time
        sys.argv = ["diagnose_live.py", "5"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                diagnose.main()
        finally:
            sys.argv, classifier_module.time = saved[0], saved[1]
            if saved[2] is not None:
                os.environ["DISPLAY"] = saved[2]
            sys.modules.pop("tools.diagnose_live", None)

    states = clf.interpreter.states_at_invoke
    assert len(states) >= 2, "추론이 두 번 이상 실행돼야 검사가 의미 있다"
    assert all(s == 0.0 for s in states), f"초기화하지 않은 추론이 있다: {states}"
    print("[PASS] test_diagnose_live_resets_state")


if __name__ == "__main__":
    test_predict_resets_state()
    test_diagnose_live_resets_state()
    print("\nAll tests done.")
