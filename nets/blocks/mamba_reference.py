"""Differentiable, checkpoint-compatible Mamba-1 reference path for CPU."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MambaReference(nn.Module):
    """Evaluate the Mamba-1 selective recurrence using PyTorch operations."""

    def __init__(self, d_model, d_state, d_conv, expand):
        super().__init__()
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = d_model * expand
        rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner)
        self.x_proj = nn.Linear(self.d_inner, rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(rank, self.d_inner)
        offsets = torch.arange(1, d_state + 1, dtype=torch.float32).log()
        self.A_log = nn.Parameter(offsets.repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        with torch.no_grad():
            scale = rank ** -0.5
            self.dt_proj.weight.uniform_(-scale, scale)
            dt = torch.empty(self.d_inner).uniform_(math.log(1e-3), math.log(1e-1)).exp()
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, tokens):
        signal, gate = self.in_proj(tokens).chunk(2, dim=-1)
        signal = F.pad(signal.transpose(1, 2), (self.d_conv - 1, 0))
        signal = F.silu(self.conv1d(signal)).transpose(1, 2).contiguous()
        delta, coefficient_b, coefficient_c = self.x_proj(signal).split(
            [self.dt_proj.in_features, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta))
        transition = (delta[..., None] * -self.A_log.exp()).exp()
        drive = (delta * signal)[..., None] * coefficient_b[:, :, None, :]
        state = tokens.new_zeros((tokens.shape[0], self.d_inner, self.d_state))
        responses = []
        for decay, impulse, readout in zip(
            transition.unbind(1), drive.unbind(1), coefficient_c.unbind(1), strict=True
        ):
            state = decay * state + impulse
            responses.append((state * readout[:, None, :]).sum(-1))
        response = torch.stack(responses, dim=1) + signal * self.D
        return self.out_proj(response * F.silu(gate))
