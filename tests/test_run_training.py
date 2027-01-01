"""
test_run_training.py
scripts/run_training.sh가 직접 모은 데이터를 지우지 않고, 모델이 새로 나오지
않으면 실패로 끝나는지 확인한다. 파이썬은 가짜 실행 파일로 바꿔 학습하지 않는다.
"""
import os
import shutil
import subprocess
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, "scripts", "run_training.sh")

PYTHON_STUB = """#!/usr/bin/env bash
if [ "$1" = "model/train.py" ] && [ "$STUB_WRITES_MODEL" = "1" ]; then
    echo new > model/ksl_model.tflite
    echo '{}' > model/holdout.json
fi
"""


def _run(tmp, writes_model):
    words = os.path.join(tmp, "data", "landmarks", "나")
    augmented = os.path.join(tmp, "data", "augmented", "나")
    dataset = os.path.join(tmp, "dataset", "NIA_SL_WORD0001_REAL01_F")
    venv_bin = os.path.join(tmp, "venv", "bin")
    for d in (words, augmented, dataset, venv_bin, os.path.join(tmp, "model")):
        os.makedirs(d)
    for name in ("0000.csv", "NIA_SL_WORD0001_REAL01_F__w00.csv", "aihub_0001.csv"):
        open(os.path.join(words, name), "w").close()
    open(os.path.join(tmp, "data", "landmarks", "README.md"), "w").close()
    open(os.path.join(augmented, "0000__aug0.csv"), "w").close()
    # 이전 실행이 남긴 모델 — 새 모델로 착각하면 안 된다
    old = os.path.join(tmp, "model", "ksl_model.tflite")
    with open(old, "w") as f:
        f.write("old\n")
    os.utime(old, (1, 1))

    python = os.path.join(venv_bin, "python")
    with open(python, "w") as f:
        f.write(PYTHON_STUB)
    os.chmod(python, 0o755)

    art = os.path.join(tmp, "art")
    env = dict(os.environ, VENV=os.path.join(tmp, "venv"), ART=art,
               STUB_WRITES_MODEL="1" if writes_model else "0")
    proc = subprocess.run(["bash", SCRIPT, os.path.join(tmp, "dataset")],
                          cwd=tmp, env=env, capture_output=True, text=True, timeout=60)
    return proc, words, art


def test_keeps_collected_data():
    with tempfile.TemporaryDirectory() as tmp:
        proc, words, art = _run(tmp, writes_model=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert os.listdir(words) == ["0000.csv"], "직접 모은 파일만 남아야 한다"
        assert os.path.exists(os.path.join(tmp, "data", "landmarks", "README.md"))
        assert not os.path.exists(os.path.join(tmp, "data", "augmented"))
        with open(os.path.join(art, "ksl_model.tflite")) as f:
            assert f.read() == "new\n"
        assert os.path.exists(os.path.join(art, "holdout.json"))
    print("[PASS] test_keeps_collected_data")


def test_stops_without_new_model():
    with tempfile.TemporaryDirectory() as tmp:
        proc, _words, art = _run(tmp, writes_model=False)
        assert proc.returncode != 0, "새 모델이 없는데 성공으로 끝났다"
        assert not os.path.exists(os.path.join(art, "ksl_model.tflite"))
    print("[PASS] test_stops_without_new_model")


if __name__ == "__main__":
    assert shutil.which("bash")
    test_keeps_collected_data()
    test_stops_without_new_model()
    print("\nAll tests done.")
