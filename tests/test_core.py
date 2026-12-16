"""Unit tests on synthetic inputs (no data files needed).  Run: python -m pytest tests"""

import numpy as np
import torch

from tidepinn import baselines, harmonics, physics
from tidepinn.constants import GRAVITY, OMEGA_EARTH
from tidepinn.data import TideData
from tidepinn.geometry import Bathymetry, Domain
from tidepinn.model import HarmonicField


def test_harmonic_fit_recovers_known_tide():
    om = harmonics.omegas_rad_per_hour(["M2", "S2", "K1"])
    t = np.arange(0, 24 * 60, 1.0)
    true = np.array([0.3, 2.5, -1.0, 0.4, 0.7, 0.2, -0.1])      # mean, cos x3, sin x3
    y = harmonics.basis(t, om) @ true
    coef = harmonics.fit(t, y, om)[:, 0]
    assert np.allclose(coef, true, atol=1e-8)
    mean, A = harmonics.to_complex(coef[:, None])
    assert np.allclose(harmonics.from_complex(mean, A)[:, 0], true)


def test_basis_derivative_matches_finite_difference():
    om = harmonics.omegas_rad_per_hour()
    t = np.array([1234.5, 5000.25])
    eps = 1e-4
    fd = (harmonics.basis(t + eps, om) - harmonics.basis(t - eps, om)) / (2 * eps)
    assert np.allclose(harmonics.basis_dt(t, om), fd, atol=1e-5)


def test_thin_plate_spline_interpolates_and_reproduces_planes():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 50, 12), rng.uniform(0, 50, 12)
    vals = rng.normal(size=12) + 1j * rng.normal(size=12)
    tps = baselines.ThinPlateSpline(x, y, vals[:, None])
    assert np.allclose(tps(x, y)[:, 0], vals)
    plane = 2.0 + 0.3 * x - 0.1 * y
    tps2 = baselines.ThinPlateSpline(x, y, plane[:, None])
    xq, yq = rng.uniform(0, 50, 5), rng.uniform(0, 50, 5)
    assert np.allclose(tps2(xq, yq)[:, 0], 2.0 + 0.3 * xq - 0.1 * yq, atol=1e-8)
    gx, gy = tps2.grad(xq, yq)
    assert np.allclose(gx, 0.3) and np.allclose(gy, -0.1)


def _toy_data(ny=12, nx=10, depth=40.0):
    lat = np.linspace(49.3, 49.6, ny); lon = np.linspace(-2.8, -2.4, nx)
    ocean = np.ones((ny, nx), bool)
    rows, cols = np.where(ocean)
    T = 24 * 40
    return TideData(lat=lat, lon=lon, depth=np.full((ny, nx), depth), ocean=ocean, rows=rows, cols=cols,
                    t_hours=np.arange(T, dtype=float), t0="2025-01-01T00:00:00",
                    h=np.zeros((T, rows.size), np.float32), u=np.zeros((T, rows.size), np.float32),
                    v=np.zeros((T, rows.size), np.float32))


def test_linear_inversion_gives_geostrophic_balance_for_steady_slope():
    """A steady sea-surface slope with negligible friction must give the
    geostrophic current V = (g / f) dEta/dx, U = 0."""
    td = _toy_data(depth=1e6)                                  # huge depth -> friction ~ 0
    dom = Domain.from_data(td)
    lat, lon = td.cell_latlon()
    x_km, _ = dom.metric_km(lat, lon)
    slope = 1e-6                                               # metres per metre
    td.h[:] = (slope * x_km * 1e3)[None, :].astype(np.float32)
    om = harmonics.omegas_rad_per_hour(["M2"])
    train = np.ones(td.t_hours.size, bool)
    g = np.arange(0, td.n_ocean, 7)
    cu, cv = baselines.linear_inversion(td, g, train, om, dom, surface="tps", min_depth=1.0)
    f = 2 * OMEGA_EARTH * np.sin(np.deg2rad(lat))
    assert np.allclose(cv[0], GRAVITY * slope / f, rtol=2e-2)
    assert np.allclose(cu[0], 0.0, atol=1e-3)


def test_physics_residual_matches_finite_differences():
    """Autograd residuals must equal the same equations evaluated with central
    finite differences of the network (checks every coordinate conversion)."""
    torch.manual_seed(0)
    td = _toy_data()
    dom = Domain.from_data(td)
    bathy = Bathymetry(td, dom)
    bathy.depth = bathy.depth.double()
    om = harmonics.omegas_rad_per_hour(["M2", "M4"])
    net = HarmonicField(om, hidden=32, n_layers=2, n_fourier=8, fourier_sigma=1.0)
    torch.nn.init.normal_(net.mlp[-1].weight, std=0.05)       # non-trivial fields
    net = net.double()
    net.time_basis = lambda tt: (torch.as_tensor(harmonics.basis(tt, om)),
                                 torch.as_tensor(harmonics.basis_dt(tt, om)))
    xn = torch.tensor([-0.3, 0.2, 0.55], dtype=torch.float64)
    yn = torch.tensor([0.1, -0.4, 0.3], dtype=torch.float64)
    t = np.array([10.0, 200.0, 500.0])
    rm, ru, rv = physics.residuals(net, bathy, dom, xn, yn, t)

    phi = torch.as_tensor(harmonics.basis(t, om))
    fields = lambda x, y: (net.coeffs(x, y) * phi[:, None, :]).sum(-1).detach()
    eps = 1e-6
    F = fields(xn, yn)
    Fx = (fields(xn + eps, yn) - fields(xn - eps, yn)) / (2 * eps)
    Fy = (fields(xn, yn + eps) - fields(xn, yn - eps)) / (2 * eps)
    Ft = (net.coeffs(xn, yn) * torch.as_tensor(harmonics.basis_dt(t, om))[:, None, :]).sum(-1).detach() / 3600
    h, u, v = F.unbind(-1)
    H = 40.0 + h
    lat = torch.deg2rad(dom.lat0 + (yn + 1) * 0.5 * (dom.lat1 - dom.lat0))
    R = physics.R_EARTH
    kx = 1 / (R * torch.cos(lat) * dom.dlam_dxn); ky = 1 / (R * dom.dphi_dyn)
    f = 2 * OMEGA_EARTH * torch.sin(lat)
    tan = torch.tan(lat)
    sp = torch.sqrt(u * u + v * v + 1e-8)
    mass = Ft[:, 0] + kx * (u * Fx[:, 0] + H * Fx[:, 1]) + ky * (v * Fy[:, 0] + H * Fy[:, 2]) - H * v * tan / R
    mu = (Ft[:, 1] + u * kx * Fx[:, 1] + v * ky * Fy[:, 1] - u * v * tan / R - f * v
          + GRAVITY * kx * Fx[:, 0] + physics.DRAG_COEFF * sp * u / H)
    mv = (Ft[:, 2] + u * kx * Fx[:, 2] + v * ky * Fy[:, 2] + u * u * tan / R + f * u
          + GRAVITY * ky * Fy[:, 0] + physics.DRAG_COEFF * sp * v / H)
    assert torch.allclose(rm.detach() * physics.MASS_SCALE, mass, rtol=1e-5, atol=1e-12)
    assert torch.allclose(ru.detach() * physics.MOM_SCALE, mu, rtol=1e-5, atol=1e-14)
    assert torch.allclose(rv.detach() * physics.MOM_SCALE, mv, rtol=1e-5, atol=1e-14)
