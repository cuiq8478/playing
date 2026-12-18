import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class PianoFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=256)
        self.state_encoder = nn.Sequential(
            nn.Linear(observation_space["state"].shape[-1], 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
        )
        self.history_encoder = nn.GRU(256, 128, batch_first=True)
        self.note_encoder = nn.Linear(observation_space["score"].shape[-1], 128)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.0,
            activation="gelu", batch_first=True,
        )
        self.score_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.fusion = nn.Sequential(nn.Linear(256, 512), nn.Tanh(), nn.Linear(512, 256), nn.Tanh())

    def forward(self, observations):
        states = self.state_encoder(observations["state"])
        _, hidden = self.history_encoder(states)
        notes = observations["score"]
        valid = notes[..., -1] > 0.5
        padding = ~valid
        padding = padding.clone()
        padding[~valid.any(dim=1), 0] = False
        encoded = self.score_encoder(self.note_encoder(notes), src_key_padding_mask=padding)
        weights = valid.unsqueeze(-1).to(encoded.dtype)
        goal = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        return self.fusion(torch.cat([hidden[-1], goal], dim=-1))


def policy_kwargs():
    return {
        "features_extractor_class": PianoFeatures,
        "net_arch": {"pi": [256], "vf": [256]},
        "activation_fn": nn.Tanh,
        "log_std_init": -1.5,
        "ortho_init": True,
        "share_features_extractor": False,
    }
