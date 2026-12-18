from collections import deque

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from piano_rl.events import PerformanceTracker
from piano_rl.keyboard import KEYS
from piano_rl.physics import CONTROL_DT, RESIDUAL_SCALE, PianoPhysics
from piano_rl.planner import ReferencePlanner
from piano_rl.score import practice_score


class PianoEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, score=None, stage="mixed", randomize=True, render_mode=None):
        super().__init__()
        if stage not in ("single", "melody", "chords", "mixed"):
            raise ValueError(f"Unknown stage: {stage}")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Use render_mode='rgb_array' for offscreen rendering")
        self.fixed_score = score
        self.stage = stage
        self.randomize = randomize
        self.render_mode = render_mode
        self.physics = PianoPhysics()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(36,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "state": spaces.Box(-10.0, 10.0, shape=(4, 361), dtype=np.float32),
            "score": spaces.Box(-1.0, 2.0, shape=(32, 12), dtype=np.float32),
        })
        self.history = deque(maxlen=4)
        self.renderer = None
        self.finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        source = self.fixed_score or practice_score(self.stage, self.np_random)
        self.planner = ReferencePlanner(source.shifted(0.60))
        self.planner.validate_reach(self.physics.limits)
        self.score = self.planner.score
        self.physics.reset(self.planner.target(0.0), self.np_random, self.randomize)
        self.tracker = PerformanceTracker(self.score)
        self.time = 0.0
        self.steps = 0
        self.previous_action = np.zeros(36, dtype=np.float32)
        self.episode_reward = 0.0
        self.finished = False
        self.history.clear()
        state = self._state()
        self.history.extend(state.copy() for _ in range(4))
        return self._observation(), {"control_delay_steps": self.physics.delay}

    def _state(self):
        physics = self.physics
        positions = physics.data.qpos[physics.robot_qpos]
        middle = physics.limits.mean(axis=1)
        radius = np.ptp(physics.limits, axis=1) / 2
        forces, _ = physics.contacts()
        state = np.concatenate([
            (positions - middle) / radius,
            physics.data.qvel[physics.robot_dofs] / 2,
            (physics.tips / [0.7, 0.2, 0.2]).flatten(),
            forces / 10, physics.depth,
            physics.data.qvel[physics.key_dofs] / 0.5,
            self.previous_action,
            (self.planner.target(self.time) - positions) / radius,
            [self.time / (self.score.duration + 0.4)],
        ])
        if self.randomize:
            state += self.np_random.normal(0, 0.001, state.shape)
        return np.clip(state, -10, 10).astype(np.float32)

    def _observation(self):
        return {"state": np.stack(self.history), "score": self.planner.tokens(self.time)}

    def step(self, action):
        if self.finished:
            raise RuntimeError("Call reset() before stepping a new episode")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (36,) or not np.isfinite(action).all():
            raise ValueError("Action must contain 36 finite values")
        action = np.clip(action, -1.0, 1.0)
        self.steps += 1
        self.time = self.steps * CONTROL_DT
        reference = self.planner.target(self.time)
        self.physics.step(reference + action * RESIDUAL_SCALE)
        if not np.isfinite(self.physics.data.qpos).all() or not np.isfinite(self.physics.data.qvel).all():
            raise FloatingPointError("Non-finite MuJoCo state")
        depth = self.physics.depth
        speeds = np.maximum(0, -self.physics.data.qvel[self.physics.key_dofs])
        event_reward = self.tracker.update(self.time, depth, speeds)
        expected = np.zeros(len(KEYS), dtype=bool)
        for note in self.score.notes:
            if note.start + 0.04 <= self.time <= note.end:
                expected[note.pitch - 21] = True
        coverage = float(depth[expected].clip(0, 1).mean()) if expected.any() else 0.0
        wrong_depth = float(depth[~expected].sum())
        position_error = self.physics.data.qpos[self.physics.robot_qpos] - reference
        tracking = float(np.exp(-np.mean((position_error / 0.01) ** 2)))
        forces, collision = self.physics.contacts()
        force_excess = float(np.maximum(forces - 5.0, 0).sum())
        reward = event_reward + 0.10 * coverage + 0.03 * tracking - 0.03 * wrong_depth
        reward -= 0.01 * float(np.mean(action ** 2)) + 0.02 * float(np.mean((action - self.previous_action) ** 2))
        reward -= 0.05 * force_excess + float(collision)
        failure = collision or forces.max() > 20.0
        self.finished = bool(failure or self.time >= self.score.duration + 0.4)
        if self.finished:
            missing = ~np.isfinite(self.tracker.onsets) & ~self.tracker.missed
            reward -= 2.0 * int(missing.sum())
            self.tracker.missed[missing] = True
            reward -= 0.4 * len(self.tracker.holding)
        self.episode_reward += reward
        self.previous_action = action.copy()
        self.history.append(self._state())
        info = {
            "metrics": self.tracker.metrics(), "time": self.time,
            "failure": "finger_collision" if collision else ("excessive_force" if failure else None),
            "reward_terms": {"events": event_reward, "coverage": coverage, "tracking": tracking, "wrong_depth": wrong_depth},
        }
        if self.finished:
            info["episode_return"] = self.episode_reward
        return self._observation(), float(reward), self.finished, False, info

    def frame(self):
        return {
            "time": self.time,
            "depth": self.physics.depth.round(4).tolist(),
            "tips": self.physics.tips.round(5).tolist(),
            "wrists": self.physics.data.xpos[self.physics.wrist_bodies].round(5).tolist(),
            "target_pitches": [note.pitch for note in self.score.notes if note.start <= self.time < note.end],
        }

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.physics.model, height=720, width=1280)
        self.renderer.update_scene(self.physics.data, camera="piano")
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
