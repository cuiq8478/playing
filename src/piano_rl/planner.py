import numpy as np

from piano_rl.keyboard import FINGER_OFFSETS, KEY_BY_PITCH, TIP_RADIUS
from piano_rl.physics import HANDS


def smoothstep(value):
    fraction = np.clip(value, 0.0, 1.0)
    return fraction * fraction * (3 - 2 * fraction)


class ReferencePlanner:
    def __init__(self, score):
        self.score = score.assigned()
        self.by_finger = {
            (hand, finger): [note for note in self.score.notes if note.hand == hand and note.finger == finger]
            for hand in HANDS for finger in range(5)
        }

    def fingertip(self, notes, time):
        if not notes:
            return None
        previous = None
        for note in notes:
            key = KEY_BY_PITCH[note.pitch]
            hover = key.target + [0, 0, TIP_RADIUS + 0.025]
            down = key.target + [0, 0, TIP_RADIUS - key.travel - 0.002]
            if time <= note.end + 0.10:
                if time > note.end:
                    return down + smoothstep((time - note.end) / 0.08) * (hover - down)
                if time >= note.start - 0.08:
                    strike = 0.10 - 0.04 * note.velocity / 127
                    return hover + smoothstep((time - note.start + 0.06) / strike) * (down - hover)
                if previous is None:
                    return hover
                previous_key = KEY_BY_PITCH[previous.pitch]
                previous_hover = previous_key.target + [0, 0, TIP_RADIUS + 0.025]
                previous_hover[2] = max(previous_hover[2], hover[2])
                high_hover = hover.copy()
                high_hover[2] = previous_hover[2]
                available = max(note.start - 0.12 - (previous.end + 0.10), 0.02)
                blend = smoothstep((time - previous.end - 0.10) / available)
                return previous_hover + blend * (high_hover - previous_hover)
            previous = note
        return KEY_BY_PITCH[notes[-1].pitch].target + [0, 0, TIP_RADIUS + 0.025]

    def target(self, time):
        targets = []
        for hand in HANDS:
            fingertips = [self.fingertip(self.by_finger[hand, finger], time) for finger in range(5)]
            anchors = [tip[0] - FINGER_OFFSETS[finger] for finger, tip in enumerate(fingertips) if tip is not None]
            wrist_x = float(np.mean(anchors)) if anchors else (-0.18 if hand == "left" else 0.18)
            wrist = np.array([wrist_x, 0.06, 0.10])
            targets.extend([wrist_x, 0.0, 0.0])
            for finger, tip in enumerate(fingertips):
                if tip is None:
                    tip = wrist + [FINGER_OFFSETS[finger], -0.085, -0.04]
                targets.extend(tip - wrist - [FINGER_OFFSETS[finger], 0, 0])
        return np.asarray(targets, dtype=np.float64)

    def validate_reach(self, limits):
        times = np.arange(0, self.score.duration + 0.15, 0.02)
        for time in times:
            target = self.target(time)
            if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
                raise ValueError(f"Score exceeds surrogate hand workspace at {time:.2f} s; simplify the chord or provide explicit hand/finger assignments")

    def tokens(self, time, lookahead=2.0, capacity=32):
        result = np.zeros((capacity, 12), dtype=np.float32)
        visible = [note for note in self.score.notes if note.end >= time - 0.12 and note.start <= time + lookahead]
        for index, note in enumerate(visible[:capacity]):
            key = KEY_BY_PITCH[note.pitch]
            result[index] = [
                note.pitch / 127, np.clip((note.start - time) / lookahead, -1, 1),
                np.clip((note.end - time) / lookahead, -1, 1), note.velocity / 127,
                -1 if note.hand == "left" else 1, note.finger / 4,
                key.x, key.target[1] / 0.15, key.height / 0.012,
                key.width / 0.0235, key.travel / 0.010, 1,
            ]
        return result
