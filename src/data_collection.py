import csv
import os
import sys
import cv2
import mediapipe as mp
from src.preprocessing import normalize_hands

RAW_DIR = os.path.join("dataset", "raw", "isl")
OUT_DIR = os.path.join("dataset", "processed")


def convert(split, max_per_class):
    split_dir = os.path.join(RAW_DIR, split)
    save_path = os.path.join(OUT_DIR, f"landmarks_{split.lower()}.csv")
    os.makedirs(OUT_DIR, exist_ok=True)

    detector = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5
    )
    saved, skipped = 0, 0

    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        for label in sorted(os.listdir(split_dir)):
            folder = os.path.join(split_dir, label)
            if not os.path.isdir(folder):
                continue
            for name in sorted(os.listdir(folder))[:max_per_class]:
                img = cv2.imread(os.path.join(folder, name))
                if img is None:
                    continue
                result = detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not result.multi_hand_landmarks:
                    skipped += 1
                    continue
                found = [[(p.x, p.y, p.z) for p in h.landmark]
                         for h in result.multi_hand_landmarks]
                writer.writerow([label] + normalize_hands(found).tolist())
                saved += 1
            print("done:", label)

    print(split, "| saved rows:", saved, "| skipped (no hand found):", skipped)


if __name__ == "__main__":
    split = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    convert(split, limit)