from dataclasses import dataclass

import numpy as np

LOWEST_PITCH = 21
HIGHEST_PITCH = 108
WHITE_WIDTH = 0.0235
BLACK_CLASSES = {1, 3, 6, 8, 10}
FINGER_OFFSETS = np.linspace(-2, 2, 5) * WHITE_WIDTH
TIP_RADIUS = 0.006


@dataclass(frozen=True)
class Key:
    pitch: int
    x: float
    black: bool

    @property
    def width(self):
        return 0.013 if self.black else WHITE_WIDTH - 0.001

    @property
    def height(self):
        return 0.012 if self.black else 0.0

    @property
    def travel(self):
        return 0.008 if self.black else 0.010

    @property
    def target(self):
        return np.array([self.x, 0.095 if self.black else 0.030, self.height])


def build_keyboard():
    white_count = 0
    keys = []
    for pitch in range(LOWEST_PITCH, HIGHEST_PITCH + 1):
        black = pitch % 12 in BLACK_CLASSES
        position = (white_count - 0.5 if black else white_count) * WHITE_WIDTH
        keys.append(Key(pitch, position, black))
        if not black:
            white_count += 1
    center = (white_count - 1) * WHITE_WIDTH / 2
    return tuple(Key(key.pitch, key.x - center, key.black) for key in keys)


KEYS = build_keyboard()
KEY_BY_PITCH = {key.pitch: key for key in KEYS}
