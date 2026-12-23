"""Harmonic neural field.

A small network maps a position (xn, yn) to the harmonic coefficients of the
three fields (sea level h, velocities u and v):

    F(x, y, t) = c0(x, y) + sum_k [ a_k(x, y) cos(w_k t) + b_k(x, y) sin(w_k t) ]

Time enters only through the fixed tidal frequencies w_k, so the model:
  * extrapolates to future dates exactly like a classical tide table,
  * has exact, analytic time derivatives (no autograd in time),
  * is cheap: one network pass per position serves any number of times.
Spatial derivatives come from autograd with respect to (xn, yn).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from . import harmonics


class HarmonicField(nn.Module):
    def __init__(self, omegas_rad_per_hour: np.ndarray, hidden: int = 256, n_layers: int = 4,
                 n_fourier: int = 64, fourier_sigma: float = 2.0, activation: str = "tanh",
                 h_scale: float = 1.0, uv_scale: float = 1.0, seed: int = 0, arch: str = "mlp",
                 fourier_sigma2: float = 0.0):
        super().__init__()
        self.omegas = np.asarray(omegas_rad_per_hour, np.float64)
        self.n_coef = 1 + 2 * self.omegas.size
        gen = torch.Generator().manual_seed(seed)
        # Random Fourier features in space let the network represent sharp
        # current gradients around headlands (Tancik et al. 2020).
        self.register_buffer("B", torch.randn(2, n_fourier, generator=gen) * fourier_sigma)
        # Multi-scale features (Wang, Wang & Perdikaris 2021): a second embedding at a
        # finer scale goes through the same trunk; the two are joined before the head.
        self.multiscale = fourier_sigma2 > 0
        if self.multiscale:
            self.register_buffer("B2", torch.randn(2, n_fourier, generator=gen) * fourier_sigma2)
        self.register_buffer("out_scale", torch.tensor([h_scale, uv_scale, uv_scale]).view(1, 3, 1))
        act = {"tanh": nn.Tanh, "silu": nn.SiLU}[activation]
        layers: list[nn.Module] = [nn.Linear(2 + 2 * n_fourier, hidden), act()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), act()]
        layers.append(nn.Linear(hidden * (2 if fourier_sigma2 > 0 else 1), 3 * self.n_coef))
        self.mlp = nn.Sequential(*layers)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        # Start every field at exactly zero. The gauges only constrain h, so
        # the u, v rows of the last layer receive no gradient until physics is
        # switched on: velocities then grow from rest, driven by the fitted
        # sea-surface slopes, instead of from random noise.
        nn.init.zeros_(self.mlp[-1].weight)
        # "modified" = gated MLP (Wang, Teng & Perdikaris 2021): two extra encoders
        # U, V of the input, and every hidden layer mixes them, H <- (1 - Z) U + Z V.
        self.arch = arch
        if arch == "modified":
            n_in = 2 + 2 * n_fourier
            self.enc_u = nn.Linear(n_in, hidden)
            self.enc_v = nn.Linear(n_in, hidden)
            for m in (self.enc_u, self.enc_v):
                nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
        elif arch != "mlp":
            raise ValueError(f"unknown arch {arch!r}")

    def coeffs(self, xn: torch.Tensor, yn: torch.Tensor) -> torch.Tensor:
        """(N,) positions -> (N, 3, 1+2K) harmonic coefficients for (h, u, v)."""
        xy = torch.stack([xn, yn], dim=-1)
        if not self.multiscale:
            return self.mlp(self._trunk_input(xy, self.B)).view(-1, 3, self.n_coef) * self.out_scale
        H = torch.cat([self._trunk(self._trunk_input(xy, B)) for B in (self.B, self.B2)], dim=-1)
        return self.mlp[-1](H).view(-1, 3, self.n_coef) * self.out_scale

    @staticmethod
    def _trunk_input(xy, B):
        proj = 2.0 * math.pi * xy @ B
        return torch.cat([xy, torch.sin(proj), torch.cos(proj)], dim=-1)

    def _trunk(self, feats):
        """Hidden layers only (everything but the output layer)."""
        if self.arch == "mlp":
            return self.mlp[:-1](feats)
        act = self.mlp[1]
        U, V = act(self.enc_u(feats)), act(self.enc_v(feats))
        H = feats
        for i in range(0, len(self.mlp) - 1, 2):
            Z = self.mlp[i + 1](self.mlp[i](H))
            H = (1.0 - Z) * U + Z * V
        return H

    def time_basis(self, t_hours) -> tuple[torch.Tensor, torch.Tensor]:
        """Basis and its time derivative (per hour), each (T, 1+2K) float32.
        Built in float64 first: phases w*t are too large for float32."""
        t = np.asarray(t_hours.detach().cpu() if torch.is_tensor(t_hours) else t_hours, np.float64)
        phi = torch.as_tensor(harmonics.basis(t, self.omegas), dtype=torch.float32)
        dphi = torch.as_tensor(harmonics.basis_dt(t, self.omegas), dtype=torch.float32)
        return phi, dphi

    def fields_at(self, xn, yn, t_hours):
        """Paired evaluation: point i at time i. Returns (fields, d/dt per hour), each (N, 3)."""
        c = self.coeffs(xn, yn)
        phi, dphi = self.time_basis(t_hours)
        return (c * phi[:, None, :]).sum(-1), (c * dphi[:, None, :]).sum(-1)

    @torch.no_grad()
    def harmonic_coefficients(self, xn: np.ndarray, yn: np.ndarray, batch: int = 4096) -> np.ndarray:
        """Coefficients at many positions as numpy (3, 1+2K, N), matching harmonics.fit layout."""
        out = []
        for i in range(0, len(xn), batch):
            c = self.coeffs(torch.as_tensor(xn[i:i + batch], dtype=torch.float32),
                            torch.as_tensor(yn[i:i + batch], dtype=torch.float32))
            out.append(c.numpy())
        return np.concatenate(out, 0).transpose(1, 2, 0).astype(np.float64)
