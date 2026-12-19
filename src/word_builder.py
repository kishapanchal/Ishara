import time


class WordBuilder:
    def __init__(self, hold_seconds=1.5):
        self.hold_seconds = hold_seconds
        self.text = ""
        self.candidate = None
        self.start = 0.0
        self.locked = False

    def update(self, letter):
        """Call once per frame. Returns progress from 0 to 1 for the hold bar."""
        now = time.time()
        if letter is None:
            self.candidate = None
            self.locked = False
            return 0.0
        if letter != self.candidate:
            self.candidate = letter
            self.start = now
            self.locked = False
            return 0.0
        if self.locked:
            return 1.0
        progress = (now - self.start) / self.hold_seconds
        if progress >= 1.0:
            self.text += letter
            self.locked = True
            return 1.0
        return progress

    def add_space(self):
        self.text += " "

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""