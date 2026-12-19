import os
from collections import deque, Counter
import joblib
import numpy as np
from src.preprocessing import normalize_hands

MODEL_PATH = os.path.join("models", "sign_classifier.pkl")


class SignPredictor:
    def __init__(self, window=10, min_votes=7, min_conf=0.6):
        self.model = joblib.load(MODEL_PATH)
        self.recent = deque(maxlen=window)
        self.min_votes = min_votes
        self.min_conf = min_conf

    def predict(self, hands):
        """Returns (letter, confidence). Letter is None if not sure yet."""
        if not hands:
            self.recent.clear()
            return None, 0.0

        features = normalize_hands(hands).reshape(1, -1)
        probs = self.model.predict_proba(features)[0]
        best = int(np.argmax(probs))
        letter = self.model.classes_[best]
        conf = float(probs[best])

        # only keep confident guesses, then let the last few frames vote
        self.recent.append(letter if conf >= self.min_conf else None)
        votes = Counter(l for l in self.recent if l is not None)
        if votes:
            top, count = votes.most_common(1)[0]
            if count >= self.min_votes:
                return top, conf
        return None, conf