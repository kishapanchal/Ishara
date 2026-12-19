import cv2
import mediapipe as mp
class HandTracker:
    def __init__(self, max_hands=2, detection_conf=0.7, tracking_conf=0.7):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.drawer = mp.solutions.drawing_utils
        self.results = None

    def find_hands(self, frame, draw=True):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb)
        if self.results.multi_hand_landmarks and draw:
            for hand in self.results.multi_hand_landmarks:
                self.drawer.draw_landmarks(
                    frame, hand, self.mp_hands.HAND_CONNECTIONS
                )
        return frame

    def get_hands(self):
        """Returns a list of hands. Each hand is a list of 21 (x, y, z) points."""
        if self.results and self.results.multi_hand_landmarks:
            hands = []
            for hand in self.results.multi_hand_landmarks:
                hands.append([(p.x, p.y, p.z) for p in hand.landmark])
            return hands
        return []