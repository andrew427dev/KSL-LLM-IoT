"""
collect_data.py
KSL 수화 데이터 수집 스크립트.
카메라 앞에서 각 수화 단어를 수행하면 랜드마크를 CSV로 저장합니다.

Usage:
    python collect_data.py --word 나 --samples 100
"""

import cv2
import numpy as np
import os
import argparse
import re
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.hand_tracker import HandTracker
from config.settings import (
    KSL_LABELS, SEQUENCE_LENGTH, CAMERA_INDEX, PRESENCE_FLAG_START,
)


def next_index(save_dir):
    """직접 모은 파일(NNNN.csv) 중 가장 큰 번호의 다음 번호.

    같은 폴더의 AI Hub 변환본은 재학습 때 지워져 개수가 달라지므로 세지 않는다.
    """
    numbers = [int(m.group(1)) for f in os.listdir(save_dir)
               if (m := re.fullmatch(r"([0-9]+)\.csv", f))]
    return max(numbers, default=-1) + 1


def save_sequence(save_dir, seq):
    """다음 번호로 저장하고 경로를 돌려준다. 이미 있는 파일은 덮어쓰지 않는다.

    저장하다 실패하면 덜 쓴 파일이 학습에 섞이지 않게 지우고 오류를 다시 낸다.
    """
    index = next_index(save_dir)
    while True:
        path = os.path.join(save_dir, f"{index:04d}.csv")
        try:
            f = open(path, "x")
        except FileExistsError:
            index += 1
            continue
        # 여기부터 path는 이번에 새로 만든 파일이다
        try:
            with f:
                np.savetxt(f, seq, delimiter=",")
        except BaseException:  # 저장 중 Ctrl+C도 포함
            os.remove(path)
            raise
        return path


def collect(word, num_samples, output_dir="data/landmarks"):
    if word not in KSL_LABELS:
        print(f"[Collect] '{word}' is not in KSL_LABELS. Check config/settings.py")
        return

    save_dir = os.path.join(output_dir, word)
    os.makedirs(save_dir, exist_ok=True)

    print(f"[Collect] Word: '{word}' | Next: {next_index(save_dir):04d}.csv | "
          f"Target: {num_samples}")

    tracker = HandTracker()
    cap = cv2.VideoCapture(CAMERA_INDEX)

    saved = 0
    sequence_buffer = []
    collecting = False

    print("\n  [SPACE] — 수집 시작/정지")
    print("  [q]     — 종료\n")

    while saved < num_samples:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        landmarks = tracker.extract_landmarks(frame)

        status = f"Collecting: {collecting} | Saved: {saved}/{num_samples}"
        cv2.putText(frame, f"Word: {word}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, status, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # 좌/우 presence flag 라이브 표시 — 어느 손이 잡히는지 즉시 확인
        if landmarks is not None:
            lp = landmarks[PRESENCE_FLAG_START] > 0.5
            rp = landmarks[PRESENCE_FLAG_START + 1] > 0.5
            hands_status = f"Hands  L:{'O' if lp else '-'}  R:{'O' if rp else '-'}"
        else:
            hands_status = "Hands  L:-  R:-"
        cv2.putText(frame, hands_status, (10, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 2)

        if collecting and landmarks is not None:
            sequence_buffer.append(landmarks)
            cv2.putText(frame, f"Frame: {len(sequence_buffer)}/{SEQUENCE_LENGTH}",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)

            if len(sequence_buffer) == SEQUENCE_LENGTH:
                seq = np.array(sequence_buffer)
                fname = save_sequence(save_dir, seq)
                print(f"  Saved: {fname}")
                saved += 1
                sequence_buffer = []
                collecting = False

        tracker.draw_landmarks(frame)
        cv2.imshow(f"KSL Data Collector — {word}", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            collecting = not collecting
            sequence_buffer = []
            print(f"  Collecting: {collecting}")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    tracker.release()
    print(f"\n[Collect] Done. Total saved for '{word}': {saved}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--word", required=True, help="수화 단어 (KSL_LABELS 중 하나)")
    parser.add_argument("--samples", type=int, default=100, help="수집할 샘플 수")
    args = parser.parse_args()
    collect(args.word, args.samples)
