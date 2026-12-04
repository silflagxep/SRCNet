"""Content-conditioned cross-depth response cooperation."""

import math

import torch
from torch import nn


class CrossDepthResponseCooperation(nn.Module):
    """Interact over state and transition tokens, then pool using static queries."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(128, 64), nn.GELU())
        self.interaction = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True, layer_norm_eps=1e-5,
        )
        self.norm = nn.LayerNorm(64, eps=1e-5)
        self.gate = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.readout = nn.Sequential(
            nn.LayerNorm(128, eps=1e-5), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)
        )
        for linear in (self.gate[-1], self.readout[-1]):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)
        self.query_projection = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32))
        self.key_projection = nn.Linear(64, 32, bias=False)
        nn.init.zeros_(self.key_projection.weight)

    @staticmethod
    def _position(depths):
        scales = torch.exp(
            torch.arange(0, 64, 2, device=depths.device, dtype=torch.float32)
            * (-math.log(10000.0) / 64)
        )
        phase = depths.float().unsqueeze(-1) * scales
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)

    def _pool(self, sequence, depths, query):
        hidden = self.projection(sequence) + self._position(depths).unsqueeze(0)
        context = self.norm(self.interaction(hidden))
        keys = self.key_projection(context)
        compatibility = (keys * query[:, None, :]).sum(-1) / math.sqrt(32.0)
        weights = (self.gate(context).squeeze(-1) + compatibility).softmax(dim=1)
        return (weights.unsqueeze(-1) * context).sum(dim=1), weights

    def forward(self, states, static_query, *, return_routing=False):
        """Map [B*16, 24, 128] and [B*16, 64] to a [B] logit correction."""
        depths = torch.arange(1, 25, dtype=torch.float32, device=states.device)
        transitions = states[:, 1:] - states[:, :-1]
        query = self.query_projection(static_query)
        state, state_weights = self._pool(states, depths, query)
        transition, transition_weights = self._pool(
            transitions, (depths[1:] + depths[:-1]) / 2, query
        )
        regions = torch.cat((state, transition), dim=-1).reshape(-1, 16, 128)
        delta = 2 * self.readout(regions.mean(dim=1)).squeeze(-1)
        if return_routing:
            return delta, {
                "layer_weights": state_weights.reshape(-1, 16, 24),
                "transition_weights": transition_weights.reshape(-1, 16, 23),
            }
        return delta
