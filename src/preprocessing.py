import numpy as np


def normalize_hands(hands):
    """Takes a list of hands (each 21 points of x, y, z) and returns 126 numbers.
    Works for one hand or two. Missing second hand becomes zeros."""
    if not hands:
        return None

    # sort left to right so the order is always the same
    hands = sorted(hands, key=lambda h: h[0][0])[:2]
    pts = np.array(hands, dtype=np.float32)        # shape (n, 21, 3)

    centre = pts.reshape(-1, 3).mean(axis=0)       # one shared centre for both hands
    pts = pts - centre
    biggest = np.max(np.abs(pts))
    if biggest > 0:
        pts = pts / biggest

    out = np.zeros((2, 21, 3), dtype=np.float32)   # always room for two hands
    out[:len(pts)] = pts
    return out.flatten()                           # 126 numbers