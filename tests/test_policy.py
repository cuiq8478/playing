import numpy as np
import torch

from piano_rl.env import PianoEnv
from piano_rl.policy import PianoFeatures
from piano_rl.policy import policy_kwargs


def test_empty_score_padding_and_mixed_batches_have_finite_gradients():
    torch.set_num_threads(1)
    env = PianoEnv(stage="single", randomize=False)
    try:
        observation, _ = env.reset(seed=4)
        batch = {key: torch.as_tensor(np.stack([value, value])) for key, value in observation.items()}
        batch["score"][0] = 0
        extractor = PianoFeatures(env.observation_space)
        output = extractor(batch)
        assert output.shape == (2, 256)
        assert torch.isfinite(output).all()
        output.square().mean().backward()
        assert all(torch.isfinite(parameter.grad).all() for parameter in extractor.parameters() if parameter.grad is not None)
    finally:
        env.close()


def test_value_updates_do_not_backpropagate_into_actor_encoder():
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    env = PianoEnv(stage="single", randomize=False)
    try:
        observation, _ = env.reset(seed=4)
        model = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs(), n_steps=8, batch_size=4, device="cpu")
        batch, _ = model.policy.obs_to_tensor(observation)
        model.policy.predict_values(batch).square().mean().backward()
        assert all(parameter.grad is None for parameter in model.policy.pi_features_extractor.parameters())
        assert any(parameter.grad is not None for parameter in model.policy.vf_features_extractor.parameters())
    finally:
        env.close()
