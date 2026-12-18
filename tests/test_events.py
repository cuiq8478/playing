import numpy as np
import pytest

from piano_rl.events import PerformanceTracker
from piano_rl.score import Note, Score


def test_holding_a_key_does_not_retrigger_notes():
    tracker = PerformanceTracker(Score((Note(60, 0, 0.3), Note(60, 0.5, 0.3))))
    depth = np.zeros(88)
    speed = np.full(88, 0.2)
    depth[60 - 21] = 1
    tracker.update(0.0, depth, speed)
    tracker.update(0.1, depth, speed)
    tracker.update(0.5, depth, speed)
    tracker.update(0.7, depth, speed)
    assert tracker.metrics()["correct_notes"] == 1
    assert tracker.metrics()["missed_notes"] == 1
    assert len(tracker.events) == 1


def test_release_allows_repeated_note():
    tracker = PerformanceTracker(Score((Note(60, 0, 0.3), Note(60, 0.5, 0.3))))
    depth = np.zeros(88)
    speed = np.full(88, 0.2)
    for time, value in [(0, 1), (0.3, 0), (0.5, 1), (0.8, 0)]:
        depth[60 - 21] = value
        tracker.update(time, depth, speed)
    assert tracker.metrics()["recall"] == 1
    assert tracker.metrics()["release_recall"] == 1
    assert tracker.metrics()["release_mae_seconds"] == pytest.approx(0)


@pytest.mark.parametrize("delay,success", [(0.04, 1.0), (0.10, 0.0)])
def test_mixed_chord_requires_simultaneous_physical_onsets(delay, success):
    tracker = PerformanceTracker(Score((Note(60, 0, 0.4), Note(61, 0, 0.4))))
    depth = np.zeros(88)
    depth[60 - 21] = 1
    tracker.update(0, depth, np.ones(88))
    depth[61 - 21] = 1
    tracker.update(delay, depth, np.ones(88))
    assert tracker.metrics()["mixed_chord_success_rate"] == success


def test_wrong_note_penalty_and_precision():
    tracker = PerformanceTracker(Score((Note(60, 0, 0.4),)))
    depth = np.zeros(88)
    depth[[60 - 21, 62 - 21]] = 1
    tracker.update(0, depth, np.ones(88))
    assert tracker.metrics()["precision"] == 0.5
    assert tracker.metrics()["false_notes"] == 1
