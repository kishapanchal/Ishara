import cv2
from src.hand_tracking import HandTracker
from src.prediction import SignPredictor
from src.word_builder import WordBuilder


def main():
    cap = cv2.VideoCapture(0)
    tracker = HandTracker()
    predictor = SignPredictor()
    builder = WordBuilder()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # the model reads the normal (unflipped) frame, like the dataset images
        frame = tracker.find_hands(frame)
        hands = tracker.get_hands()
        letter, conf = predictor.predict(hands)
        progress = builder.update(letter)

        # mirror only for what you see on screen
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        shown = letter if letter else "-"
        cv2.putText(frame, f"Sign: {shown}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(frame, f"Confidence: {conf:.2f}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.rectangle(frame, (10, 90), (210, 105), (255, 255, 255), 1)
        cv2.rectangle(frame, (10, 90), (10 + int(200 * progress), 105), (0, 255, 0), -1)

        cv2.rectangle(frame, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, "Word: " + builder.text, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Ishara", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == 32:        # SPACE adds a space
            builder.add_space()
        elif key == 8:         # BACKSPACE deletes a letter
            builder.backspace()
        elif key == ord("c"):  # c clears the word
            builder.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()