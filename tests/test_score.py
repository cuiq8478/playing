import mido
import numpy as np
import pytest

from piano_rl.keyboard import KEYS
from piano_rl.score import Note, Score, load_midi, load_score


def test_keyboard_geometry():
    assert len(KEYS) == 88
    assert sum(not key.black for key in KEYS) == 52
    assert all(key.height > 0 and key.width < 0.02 for key in KEYS if key.black)
    assert all(key.target[1] < 0.055 for key in KEYS if not key.black)
    assert all(previous.x < following.x for previous, following in zip(KEYS, KEYS[1:]))


def test_json_chord_assigns_distinct_fingers_per_hand(tmp_path):
    path = tmp_path / "score.json"
    path.write_text('{"notes":[{"pitch":48,"start":0,"duration":0.4},{"pitch":51,"start":0,"duration":0.4},{"pitch":60,"start":0,"duration":0.4},{"pitch":61,"start":0,"duration":0.4}]}')
    score = load_score(path).assigned()
    for hand in ("left", "right"):
        fingers = [note.finger for note in score.notes if note.hand == hand]
        assert len(set(fingers)) == len(fingers) == 2


def test_midi_tempo_and_velocity_zero_note_off(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.extend([
        mido.Message("note_on", note=60, velocity=80),
        mido.Message("note_on", note=60, velocity=0, time=480),
        mido.MetaMessage("set_tempo", tempo=1000000),
        mido.Message("note_on", note=61, velocity=100, time=240),
        mido.Message("note_off", note=61, time=240),
    ])
    path = tmp_path / "tempo.mid"
    midi.save(path)
    notes = load_midi(path).notes
    assert [(note.pitch, note.start, note.duration, note.velocity) for note in notes] == [
        (60, 0.0, 0.5, 80), (61, 1.0, 0.5, 100)
    ]


def test_repeated_pitch_requires_release_gap():
    with pytest.raises(ValueError, match="between releases"):
        Score((Note(60, 0, 0.4), Note(60, 0.4, 0.4)))


def test_explicit_finger_overlap_is_rejected():
    with pytest.raises(ValueError, match="overlapping"):
        Score((Note(60, 0, 0.4, finger=2), Note(64, 0.1, 0.4, finger=2))).assigned()


@pytest.mark.parametrize("note", [
    {"pitch": 20, "start": 0, "duration": 0.4},
    {"pitch": 60, "start": np.nan, "duration": 0.4},
    {"pitch": 60, "start": 0, "duration": 0.01},
    {"pitch": 60, "start": 0, "duration": 0.4, "velocity": 0},
])
def test_invalid_notes_are_rejected(note):
    with pytest.raises(ValueError):
        Note(**note)


def test_sustain_is_explicitly_rejected(tmp_path):
    midi = mido.MidiFile()
    midi.tracks.append(mido.MidiTrack([mido.Message("control_change", control=64, value=127)]))
    path = tmp_path / "pedal.mid"
    midi.save(path)
    with pytest.raises(ValueError, match="pedal"):
        load_midi(path)
