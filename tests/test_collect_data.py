"""
test_collect_data.py
collect_data.py가 이미 있는 파일을 덮어쓰지 않고 번호를 잇는지 확인한다.

카메라, 화면, 손 검출은 가짜로 바꿔 넣으므로 cv2가 없는 CI에서도 실행한다.
"""
import contextlib
import importlib
import io
import os
import sys
import tempfile
import types

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import FEATURE_DIM, SEQUENCE_LENGTH

WORD = "나"
CONVERTED = [f"NIA_SL_WORD0001_REAL01_F__w{i:02d}.csv" for i in range(4)]


def _read_all(save_dir):
    files = {}
    for name in os.listdir(save_dir):
        with open(os.path.join(save_dir, name)) as f:
            files[name] = f.read()
    return files


def _collect(existing, samples, on_frame=lambda save_dir: None,
             on_error=lambda save_dir: None):
    """existing 파일이 있는 폴더에서 수집을 돌려 {파일명: 내용}을 돌려준다."""
    with tempfile.TemporaryDirectory() as out:
        save_dir = os.path.join(out, WORD)
        os.makedirs(save_dir)
        for name in existing:
            with open(os.path.join(save_dir, name), "w") as f:
                f.write("keep")
        calls = {"keys": 0}

        class Camera:
            def __init__(self, _index):
                pass

            def read(self):
                on_frame(save_dir)
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

            def release(self):
                pass

        class Tracker:
            def extract_landmarks(self, _frame):
                return np.ones(FEATURE_DIM, dtype=np.float32)

            def draw_landmarks(self, _frame):
                pass

            def release(self):
                pass

        def wait_key(_ms):
            # 첫 화면과 한 샘플이 저장될 때마다 SPACE를 눌러 수집을 시작한다
            calls["keys"] += 1
            return ord(" ") if calls["keys"] % SEQUENCE_LENGTH == 1 else 255

        cv2 = types.ModuleType("cv2")
        cv2.VideoCapture, cv2.waitKey = Camera, wait_key
        cv2.flip = lambda frame, _code: frame
        cv2.FONT_HERSHEY_SIMPLEX = 0
        cv2.putText = cv2.imshow = cv2.destroyAllWindows = lambda *_a: None
        tracker_module = types.ModuleType("src.hand_tracker")
        tracker_module.HandTracker = Tracker

        fakes = {"cv2": cv2, "src.hand_tracker": tracker_module}
        saved = {n: sys.modules.get(n) for n in (*fakes, "collect_data")}
        sys.modules.pop("collect_data", None)
        sys.modules.update(fakes)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                importlib.import_module("collect_data").collect(WORD, samples, out)
        except OSError:
            on_error(save_dir)  # 임시 폴더가 지워지기 전에 상태를 본다
            raise
        finally:
            for name, mod in saved.items():
                if mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = mod

        return _read_all(save_dir)


def _check(existing, expected_new):
    files = _collect(existing, len(expected_new))
    assert sorted(files) == sorted([*existing, *expected_new]), sorted(files)
    assert all(files[n] == "keep" for n in existing), "기존 파일을 덮어썼다"
    for name in expected_new:
        assert len(files[name].splitlines()) == SEQUENCE_LENGTH


def test_continues_after_largest_number():
    """변환본이 줄어 CSV 개수가 번호보다 작아져도 가장 큰 번호 다음에 저장한다."""
    collected = [f"{i:04d}.csv" for i in range(8, 18)]
    _check(CONVERTED + collected, ["0018.csv", "0019.csv"])
    print("[PASS] test_continues_after_largest_number")


def test_starts_at_zero():
    """빈 폴더와 변환본만 있는 폴더는 0000부터 저장한다."""
    _check([], ["0000.csv", "0001.csv"])
    _check([*CONVERTED, "aihub_0007.csv"], ["0000.csv"])
    print("[PASS] test_starts_at_zero")


def test_never_overwrites_file_created_meanwhile():
    """번호를 정한 뒤 같은 이름의 파일이 생겨도 덮어쓰지 않고 다음 번호를 쓴다."""
    real_listdir = os.listdir

    def create(save_dir):
        with open(os.path.join(save_dir, "0000.csv"), "w") as f:
            f.write("keep")

    # 수집 중에는 새 파일이 목록에 보이지 않게 해, 저장 직전의 충돌을 흉내 낸다
    def stale_listdir(path="."):
        caller = sys._getframe(1).f_globals.get("__name__")
        return [] if caller == "collect_data" else real_listdir(path)

    os.listdir = stale_listdir
    try:
        files = _collect([], 1, on_frame=create)
    finally:
        os.listdir = real_listdir
    assert files["0000.csv"] == "keep", "먼저 있던 파일을 덮어썼다"
    assert sorted(files) == ["0000.csv", "0001.csv"]
    print("[PASS] test_never_overwrites_file_created_meanwhile")


def test_failed_write_leaves_no_partial_file():
    """쓰다가 실패하면 새로 만든 파일만 지우고 오류를 다시 낸다."""
    left = {}

    def occupy(save_dir):
        # 저장 직전에 0000.csv가 생겨 한 번 건너뛰고 0001.csv에 쓰게 한다
        with open(os.path.join(save_dir, "0000.csv"), "w") as f:
            f.write("keep")

    real_savetxt, real_listdir = np.savetxt, os.listdir

    def stale_listdir(path="."):
        caller = sys._getframe(1).f_globals.get("__name__")
        return [] if caller == "collect_data" else real_listdir(path)

    def broken_savetxt(f, _seq, delimiter):
        left["target"] = os.path.basename(f.name)
        f.write(f"1.0{delimiter}")
        raise OSError("disk full")

    np.savetxt, os.listdir = broken_savetxt, stale_listdir
    try:
        _collect(["0005.csv"], 1, on_frame=occupy,
                 on_error=lambda save_dir: left.update(files=_read_all(save_dir)))
    except OSError as e:
        assert str(e) == "disk full"
    else:
        raise AssertionError("저장 실패가 알려지지 않았다")
    finally:
        np.savetxt, os.listdir = real_savetxt, real_listdir
    assert left["target"] == "0001.csv"
    assert left["files"] == {"0000.csv": "keep", "0005.csv": "keep"}, left["files"]
    print("[PASS] test_failed_write_leaves_no_partial_file")


if __name__ == "__main__":
    test_continues_after_largest_number()
    test_starts_at_zero()
    test_never_overwrites_file_created_meanwhile()
    test_failed_write_leaves_no_partial_file()
    print("\nAll tests done.")
