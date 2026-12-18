import json
from dataclasses import dataclass, replace
from itertools import combinations, groupby
from pathlib import Path

import mido
import numpy as np

from piano_rl.keyboard import FINGER_OFFSETS, KEY_BY_PITCH


@dataclass(frozen=True)
class Note:
    pitch: int
    start: float
    duration: float
    velocity: int = 80
    hand: str | None = None
    finger: int | None = None

    def __post_init__(self):
        if not isinstance(self.pitch, int) or self.pitch not in KEY_BY_PITCH:
            raise ValueError(f"Pitch must be a piano MIDI note (21–108): {self.pitch}")
        if not np.isfinite([self.start, self.duration]).all():
            raise ValueError("Note times must be finite")
        if self.start < 0 or self.duration < 0.10:
            raise ValueError("Start must be nonnegative; duration must be at least 0.10 s")
        if not isinstance(self.velocity, int) or not 1 <= self.velocity <= 127:
            raise ValueError("Velocity must be an integer in [1, 127]")
        if self.hand not in (None, "left", "right"):
            raise ValueError("Hand must be left or right")
        if self.finger is not None and (
            not isinstance(self.finger, int) or not 0 <= self.finger < 5
        ):
            raise ValueError("Finger must be an index in [0, 4]")

    @property
    def end(self):
        return self.start + self.duration


@dataclass(frozen=True)
class Score:
    notes: tuple[Note, ...]

    def __post_init__(self):
        if not self.notes:
            raise ValueError("The score contains no notes")
        previous = {}
        for note in sorted(self.notes, key=lambda item: item.start):
            if note.pitch in previous and note.start - previous[note.pitch] < 0.10 - 1e-8:
                raise ValueError(f"Pitch {note.pitch} needs at least 0.10 s between releases and repeats")
            previous[note.pitch] = note.end

    @property
    def duration(self):
        return max(note.end for note in self.notes)

    def shifted(self, seconds):
        return Score(tuple(replace(note, start=note.start + seconds) for note in self.notes))

    def assigned(self):
        notes = sorted(self.notes, key=lambda item: (item.start, item.pitch))
        occupied = {hand: np.full(5, -np.inf) for hand in ("left", "right")}
        assigned = []
        for _, group in groupby(notes, key=lambda item: item.start):
            group = [replace(note, hand=note.hand or ("left" if note.pitch < 60 else "right")) for note in group]
            for hand in ("left", "right"):
                chord = [note for note in group if note.hand == hand]
                if not chord:
                    continue
                available = [finger for finger in range(5) if occupied[hand][finger] <= chord[0].start + 1e-8]
                fixed = [note.finger for note in chord if note.finger is not None]
                if len(set(fixed)) != len(fixed) or any(finger not in available for finger in fixed):
                    raise ValueError("A finger cannot play overlapping notes")
                if len(chord) > len(available):
                    raise ValueError(f"More than five simultaneous notes in the {hand} hand")
                free_notes = [note for note in chord if note.finger is None]
                free_fingers = [finger for finger in available if finger not in fixed]
                positions = np.array([KEY_BY_PITCH[note.pitch].x for note in free_notes])
                if free_notes:
                    choices = list(combinations(free_fingers, len(free_notes)))
                    selection = min(choices, key=lambda choice: float(np.sum(
                        (positions - positions.mean() - FINGER_OFFSETS[list(choice)]) ** 2
                    )))
                else:
                    selection = ()
                selected = iter(selection)
                for note in chord:
                    finger = note.finger if note.finger is not None else next(selected)
                    occupied[hand][finger] = note.end + 0.10
                    assigned.append(replace(note, finger=finger))
        return Score(tuple(sorted(assigned, key=lambda item: (item.start, item.pitch))))


def load_score(path):
    path = Path(path)
    if path.suffix.lower() in (".mid", ".midi"):
        return load_midi(path)
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict) or not isinstance(content.get("notes"), list):
        raise ValueError("JSON score must contain a notes array")
    try:
        return Score(tuple(Note(**note) for note in content["notes"]))
    except TypeError as error:
        raise ValueError(f"Invalid note fields: {error}") from error


def load_midi(path):
    midi = mido.MidiFile(path)
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Only synchronous, PPQ-timed MIDI type 0/1 is supported")
    tempo = 500000
    seconds = 0.0
    held = {}
    notes = []
    for message in mido.merge_tracks(midi.tracks):
        seconds += mido.tick2second(message.time, midi.ticks_per_beat, tempo)
        if message.type == "set_tempo":
            tempo = message.tempo
        if message.type == "control_change" and message.control == 64 and message.value >= 64:
            raise ValueError("Sustain pedal is not supported; export a score without pedal events")
        if message.type not in ("note_on", "note_off") or message.channel == 9:
            continue
        key = (message.channel, message.note)
        if message.type == "note_on" and message.velocity > 0:
            if key in held:
                raise ValueError(f"Overlapping MIDI note: {message.note}")
            held[key] = (seconds, message.velocity)
        elif key in held:
            start, velocity = held.pop(key)
            notes.append(Note(message.note, start, seconds - start, velocity))
    if held:
        raise ValueError("MIDI contains notes without note_off events")
    return Score(tuple(notes))


def practice_score(stage, rng):
    if stage == "single":
        pitch = int(rng.choice([48, 49, 51, 53, 60, 61, 63, 65]))
        return Score(tuple(Note(pitch, index * 0.65, 0.30) for index in range(3)))
    if stage == "melody":
        pitches = rng.choice([60, 61, 63, 64, 66, 67], size=6)
        return Score(tuple(Note(int(pitch), index * 0.65, 0.30) for index, pitch in enumerate(pitches)))
    if stage not in ("chords", "mixed"):
        raise ValueError(f"Unknown practice stage: {stage}")
    transposition = int(rng.choice([0, 2, 5]))
    groups = [(48, 51, 60, 64, 66), (50, 54, 61, 65, 68), (48, 51, 60, 64, 66)]
    notes = []
    for index, pitches in enumerate(groups):
        for pitch in pitches:
            if stage == "chords" and pitch < 60:
                continue
            notes.append(Note(pitch + transposition, index * 0.85, 0.40, int(rng.integers(65, 105)), "left" if pitch < 60 else "right"))
    return Score(tuple(notes))
