import csv
import os
import sys
import cv2
from src.hand_tracking import HandTracker
from src.preprocessing import normalize_hands

LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
OUT_DIR = os.path.join("dataset", "processed")


def main(name):
    save_path = os.path.join(OUT_DIR, f"landmarks_{name}.csv")
    os.makedirs(OUT_DIR, exist_ok=True)

    counts = {c: 0 for c in LABELS}
    if os.path.exists(save_path):
        with open(save_path, newline="") as f:
            for row in csv.reader(f):
                if row and row[0] in counts:
                    counts[row[0]] += 1

    cap = cv2.VideoCapture(0)
    tracker = HandTracker()
    current, recording, frame_no = None, False, 0

    with open(save_path, "a", newline="") as f:
        writer = csv.writer(f)
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = tracker.find_hands(frame)     # not flipped, same as the live app
            hands = tracker.get_hands()
            frame_no += 1

            if recording and current and hands and frame_no % 3 == 0:
                writer.writerow([current] + normalize_hands(hands).tolist())
                f.flush()
                counts[current] += 1

            view = cv2.flip(frame, 1)             # mirror only for display
            top = f"Letter: {current}  Saved: {counts[current]}" if current \
                else "Press a letter key"
            state = "RECORDING" if recording else "paused (SPACE to start)"
            cv2.putText(view, top, (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0), 2)
            cv2.putText(view, f"{state} | hands seen: {len(hands)}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            cv2.imshow("Record your own", view)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:                          # ESC quits
                break
            elif key == 32:                        # SPACE starts or stops
                recording = not recording
            elif key != 255:
                ch = chr(key).upper()
                if ch in LABELS:
                    current = ch
                    recording = False

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(sys.argv[1])