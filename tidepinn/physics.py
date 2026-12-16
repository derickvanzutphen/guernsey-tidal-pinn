"""2D nonlinear shallow-water equations on the sphere, as residuals.

With h = sea level, (u, v) = depth-averaged velocity, d = still-water depth and
H = d + h the total water depth (phi = latitude):

  mass   h_t + d(Hu)/dx + d(Hv)/dy - H v tan(phi)/R                      = 0
  x-mom  u_t + u u_x + v u_y - u v tan(phi)/R - f v + g h_x + Cd|U|u/H  = 0
  y-mom  v_t + u v_x + v v_y + u^2 tan(phi)/R + f u + g h_y + Cd|U|v/H  = 0

d/dx = 1/(R cos phi) d/dlambda, d/dy = 1/R d/dphi. The bathymetry is a
differentiable function of position, so d(Hu)/dx includes the slope of the
sea bed (the legacy code dropped that term).

Residuals are divided by typical tidal magnitudes (M2 frequency x 1 m, and
x 1 m/s) so each loss term is order one.
"""

from __future__ import annotations

import numpy as np
import torch

from .constants import DRAG_COEFF, GRAVITY, M2_RAD_PER_S, MIN_DEPTH, OMEGA_EARTH, R_EARTH
from .geometry import Bathymetry, Domain
from .model import HarmonicField

MASS_SCALE = M2_RAD_PER_S * 1.0   # m/s
MOM_SCALE = M2_RAD_PER_S * 1.0    # m/s^2


def _d(y: torch.Tensor, xs: tuple[torch.Tensor, torch.Tensor]):
    """Pointwise derivatives of y w.r.t. each of xs (each output row depends
    only on its own input row, so the gradient of the sum is exact)."""
    return torch.autograd.grad(y.sum(), xs, create_graph=True)


def residuals(net: HarmonicField, bathy: Bathymetry, domain: Domain,
              xn: torch.Tensor, yn: torch.Tensor, t_hours, drag: float = DRAG_COEFF):
    """Nondimensional (mass, x-momentum, y-momentum) residuals, each (N,)."""
    xn = xn.detach().requires_grad_(True)
    yn = yn.detach().requires_grad_(True)
    F, Ft = net.fields_at(xn, yn, t_hours)
    h, u, v = F.unbind(-1)
    h_t, u_t, v_t = (Ft / 3600.0).unbind(-1)          # per second

    H = torch.clamp(bathy(xn, yn) + h, min=MIN_DEPTH)
    lat = torch.deg2rad(domain.lat0 + (yn + 1.0) * 0.5 * (domain.lat1 - domain.lat0))
    cos, tan = torch.cos(lat), torch.tan(lat)
    kx = 1.0 / (R_EARTH * cos * domain.dlam_dxn)       # converts d/dxn -> d/dx
    ky = 1.0 / (R_EARTH * domain.dphi_dyn)             # converts d/dyn -> d/dy
    f = 2.0 * OMEGA_EARTH * torch.sin(lat)

    hx, hy = _d(h, (xn, yn))
    ux, uy = _d(u, (xn, yn))
    vx, vy = _d(v, (xn, yn))
    Hu_x, _ = _d(H * u, (xn, yn))
    _, Hv_y = _d(H * v, (xn, yn))

    speed = torch.sqrt(u * u + v * v + 1e-8)
    mass = h_t + kx * Hu_x + ky * Hv_y - H * v * tan / R_EARTH
    mom_u = (u_t + u * kx * ux + v * ky * uy - u * v * tan / R_EARTH
             - f * v + GRAVITY * kx * hx + drag * speed * u / H)
    mom_v = (v_t + u * kx * vx + v * ky * vy + u * u * tan / R_EARTH
             + f * u + GRAVITY * ky * hy + drag * speed * v / H)
    return mass / MASS_SCALE, mom_u / MOM_SCALE, mom_v / MOM_SCALE


def coast_normal_flow(net: HarmonicField, xn: torch.Tensor, yn: torch.Tensor,
                      nx: torch.Tensor, ny: torch.Tensor, t_hours) -> torch.Tensor:
    """Velocity component into the coast (m/s) at coastline points; should be 0."""
    F, _ = net.fields_at(xn, yn, t_hours)
    return F[:, 1] * nx + F[:, 2] * ny


def residuals_numpy(net, bathy, domain, xn, yn, t_hours, batch: int = 8192):
    """Convenience: RMS residuals over many points (for evaluation)."""
    out = [[], [], []]
    for i in range(0, len(xn), batch):
        r = residuals(net, bathy, domain,
                      torch.as_tensor(xn[i:i + batch], dtype=torch.float32),
                      torch.as_tensor(yn[i:i + batch], dtype=torch.float32),
                      np.asarray(t_hours[i:i + batch]))
        for k in range(3):
            out[k].append(r[k].detach().numpy())
    return [float(np.sqrt(np.mean(np.concatenate(o) ** 2))) for o in out]
