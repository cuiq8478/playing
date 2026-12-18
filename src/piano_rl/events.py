from itertools import groupby

import numpy as np

from piano_rl.keyboard import KEY_BY_PITCH, KEYS


class PerformanceTracker:
    def __init__(self, score, tolerance=0.12):
        self.score = score
        self.tolerance = tolerance
        self.pressed = np.zeros(len(KEYS), dtype=bool)
        self.onsets = np.full(len(score.notes), np.nan)
        self.releases = np.full(len(score.notes), np.nan)
        self.velocities = np.full(len(score.notes), np.nan)
        self.missed = np.zeros(len(score.notes), dtype=bool)
        self.holding = {}
        self.events = []
        self.false_notes = 0

    def update(self, time, depths, speeds):
        newly_pressed = (depths >= 0.65) & ~self.pressed
        newly_released = (depths <= 0.20) & self.pressed
        reward = 0.0
        for key_index in np.flatnonzero(newly_pressed):
            pitch = KEYS[key_index].pitch
            velocity = float(np.clip(speeds[key_index] / 0.25, 0, 1))
            candidates = [index for index, note in enumerate(self.score.notes)
                          if note.pitch == pitch and np.isnan(self.onsets[index]) and not self.missed[index]
                          and abs(note.start - time) <= self.tolerance + 1e-8]
            matched = min(candidates, key=lambda index: abs(self.score.notes[index].start - time)) if candidates else None
            event = {"type": "note_on", "pitch": pitch, "time": float(time), "velocity": velocity, "matched_note": matched}
            self.events.append(event)
            if matched is None:
                self.false_notes += 1
                reward -= 1.5
            else:
                note = self.score.notes[matched]
                self.onsets[matched] = time
                self.velocities[matched] = velocity
                self.holding[pitch] = matched
                reward += 2.0 - abs(time - note.start) / self.tolerance
                reward -= 0.2 * abs(velocity - note.velocity / 127)
        for key_index in np.flatnonzero(newly_released):
            pitch = KEYS[key_index].pitch
            matched = self.holding.pop(pitch, None)
            self.events.append({"type": "note_off", "pitch": pitch, "time": float(time), "matched_note": matched})
            if matched is not None:
                self.releases[matched] = time
                error = abs(time - self.score.notes[matched].end)
                reward += 0.4 * max(-1.0, 1.0 - error / self.tolerance)
        self.pressed[newly_pressed] = True
        self.pressed[newly_released] = False
        for index, note in enumerate(self.score.notes):
            if time > note.start + self.tolerance and np.isnan(self.onsets[index]) and not self.missed[index]:
                self.missed[index] = True
                reward -= 2.0
        return reward

    def metrics(self):
        matched = np.isfinite(self.onsets)
        count = int(matched.sum())
        precision = count / max(count + self.false_notes, 1)
        recall = count / len(self.score.notes)
        onset_errors = [abs(self.onsets[index] - note.start) for index, note in enumerate(self.score.notes) if matched[index]]
        release_errors = [abs(self.releases[index] - note.end) for index, note in enumerate(self.score.notes) if np.isfinite(self.releases[index])]
        velocity_errors = [abs(self.velocities[index] - note.velocity / 127) for index, note in enumerate(self.score.notes) if matched[index]]
        mixed = []
        indices = sorted(range(len(self.score.notes)), key=lambda index: self.score.notes[index].start)
        for _, group in groupby(indices, key=lambda index: self.score.notes[index].start):
            chord = list(group)
            if len({KEY_BY_PITCH[self.score.notes[index].pitch].black for index in chord}) == 2:
                mixed.append(bool(matched[chord].all() and np.ptp(self.onsets[chord]) <= 0.08 + 1e-8))
        color_recalls = {}
        for black, label in ((False, "white"), (True, "black")):
            subset = [index for index, note in enumerate(self.score.notes) if KEY_BY_PITCH[note.pitch].black == black]
            color_recalls[f"{label}_recall"] = float(matched[subset].mean()) if subset else None
        return {
            "notes": len(self.score.notes), "correct_notes": count, "false_notes": self.false_notes,
            "missed_notes": int(self.missed.sum()), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-8),
            "onset_mae_seconds": float(np.mean(onset_errors)) if onset_errors else None,
            "release_mae_seconds": float(np.mean(release_errors)) if release_errors else None,
            "release_recall": float(np.isfinite(self.releases).sum() / len(self.score.notes)),
            "velocity_mae_proxy": float(np.mean(velocity_errors)) if velocity_errors else None,
            "mixed_chords": len(mixed),
            "mixed_chord_success_rate": float(np.mean(mixed)) if mixed else None,
            **color_recalls,
        }
