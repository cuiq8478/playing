import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from piano_rl.cli import rollout
from piano_rl.env import PianoEnv
from piano_rl.physics import CONTROL_DT, VELOCITY_LIMIT
from piano_rl.score import Note, Score, practice_score


def test_gymnasium_contract():
    env = PianoEnv(stage="single", randomize=False)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_randomized_reset_and_rollout_are_seeded():
    env = PianoEnv()
    try:
        observation, info = env.reset(seed=42)
        transition = env.step(np.zeros(36))
        repeated, repeated_info = env.reset(seed=42)
        repeated_transition = env.step(np.zeros(36))
        assert info == repeated_info
        for key in observation:
            np.testing.assert_array_equal(observation[key], repeated[key])
            np.testing.assert_array_equal(transition[0][key], repeated_transition[0][key])
        assert transition[1:4] == repeated_transition[1:4]
    finally:
        env.close()


def test_physical_baseline_plays_mixed_bimanual_chords_and_repeats():
    score = practice_score("mixed", np.random.default_rng(7))
    env = PianoEnv(score=score, randomize=False)
    try:
        result, _ = rollout(env, seed=7)
        assert result["failure"] is None
        assert result["white_recall"] == 1
        assert result["black_recall"] == 1
        assert result["false_notes"] == 0
        assert result["mixed_chord_success_rate"] == 1
        assert result["release_recall"] == 1
    finally:
        env.close()


def test_reference_workspace_and_nonfinite_actions_are_rejected():
    score = Score((Note(21, 0, 0.4, hand="left", finger=0), Note(108, 0, 0.4, hand="left", finger=4)))
    env = PianoEnv(score=score, randomize=False)
    try:
        with pytest.raises(ValueError, match="workspace"):
            env.reset(seed=1)
    finally:
        env.close()
    env = PianoEnv(stage="single", randomize=False)
    try:
        env.reset(seed=1)
        with pytest.raises(ValueError, match="finite"):
            env.step(np.full(36, np.nan))
        before = env.physics.last_target.copy()
        env.step(np.full(36, 100))
        assert np.all(np.abs(env.physics.last_target - before) <= VELOCITY_LIMIT * CONTROL_DT + 1e-8)
        assert env.observation_space.contains(env._observation())
    finally:
        env.close()
