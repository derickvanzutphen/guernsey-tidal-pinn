"""Training loop for the physics-informed harmonic field and its data-only ablation.

Loss = w_data * (gauge sea-level misfit / variance)
     + w_mass * mean(mass residual^2) + w_mom * mean(momentum residuals^2)
     + w_coast * mean((velocity into the coast / 1 m/s)^2)      (w_coast = 0 by default)

The data term only ever uses SEA LEVEL at the gauge cells during the training
period. Collocation points are drawn continuously in space (inside fully wet
grid quads) and in time (within the training period), fresh every step.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import harmonics
from .data import TideData
from .geometry import (Bathymetry, Domain, coast_faces, distance_to_land, gauge_layout, ocean_quads,
                       sample_in_quads)
from .model import HarmonicField
from .physics import coast_normal_flow, residuals


@dataclass
class TrainConfig:
    layout: str = "random:25:0"
    split: str = "2025-10-01T00:00:00"
    physics: bool = True
    steps: int = 6000                # 3000 gives the same overall error but weaker channel peaks
    lr: float = 1e-3
    lr_final_frac: float = 0.02
    n_colloc: int = 2048
    n_coast: int = 1024
    w_data: float = 1.0
    # Weights tuned on layout random:25:0 only (see tools/tune.py, outputs/tuning.md).
    # Mass is weighted very lightly on purpose: the AMM15 fields, re-gridded from the
    # model's native rotated grid, violate the continuous mass equation (about 50% of
    # the tidal rise and fall offshore, 240% near coasts), so a strong mass term pulls
    # away from the truth (1e-4 and 1e-3 were worse); switching it off is worse too.
    w_mass: float = 1e-5
    w_mom: float = 1e-1
    # The no-flow-into-land penalty is OFF by default: on the 1.5 km staircase
    # coastline its axis-aligned normals block flow along diagonal coasts and through
    # narrow channels (Little Russel peak 0.73 -> 1.33 m/s without it).
    w_coast: float = 0.0
    # Apply the mass equation only at points at least this many grid cells
    # from land (0 = everywhere). The AMM15 truth itself satisfies mass to
    # ~50% in open water but only ~240% next to coasts (see README).
    mass_min_coast_dist: float = 0.0
    warmup_steps: int = 300          # data-only steps before physics switches on
    ramp_steps: int = 300            # physics weights ramp linearly from 0 to full
    hidden: int = 256
    n_layers: int = 4
    n_fourier: int = 64
    fourier_sigma: float = 2.0
    activation: str = "tanh"
    seed: int = 0
    log_every: int = 200
    threads: int = 0                 # 0 = PyTorch default


def cell_norm(td: TideData, idx=None):
    """Normalised (xn, yn) of ocean-cell centres (grid-index based, matches Bathymetry)."""
    idx = np.arange(td.n_ocean) if idx is None else np.asarray(idx)
    ny, nx = td.ocean.shape
    return 2.0 * td.cols[idx] / (nx - 1) - 1.0, 2.0 * td.rows[idx] / (ny - 1) - 1.0


def build_model(cfg: TrainConfig) -> HarmonicField:
    return HarmonicField(harmonics.omegas_rad_per_hour(), hidden=cfg.hidden, n_layers=cfg.n_layers,
                         n_fourier=cfg.n_fourier, fourier_sigma=cfg.fourier_sigma,
                         activation=cfg.activation, seed=cfg.seed)


def train(td: TideData, cfg: TrainConfig, ckpt_path: str | Path, verbose: bool = True):
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    domain = Domain.from_data(td)
    bathy = Bathymetry(td, domain)
    quads = ocean_quads(td)
    dist_land = distance_to_land(td)
    ny, nx = td.ocean.shape
    cxn, cyn, cnx, cny = coast_faces(td)
    train_mask, _ = td.time_split(cfg.split)
    t_train = td.t_hours[train_mask]

    gauge_idx, labels = gauge_layout(td, cfg.layout)
    gxn, gyn = cell_norm(td, gauge_idx)
    gxn_t = torch.as_tensor(gxn, dtype=torch.float32)
    gyn_t = torch.as_tensor(gyn, dtype=torch.float32)
    h_obs = torch.as_tensor(td.h[train_mask][:, gauge_idx].T.copy())        # (G, T)
    h_var = float(h_obs.var())

    model = build_model(cfg)
    phi_train, _ = model.time_basis(t_train)                                # (T, P)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps, eta_min=cfg.lr * cfg.lr_final_frac)

    history: dict[str, list] = {k: [] for k in ("step", "total", "data", "mass", "mom", "coast", "seconds")}
    if verbose:
        mode = "PINN" if cfg.physics else "data-only"
        print(f"[{mode}] layout={cfg.layout} gauges={len(gauge_idx)} train hours={t_train.size} "
              f"steps={cfg.steps} colloc={cfg.n_colloc}")
    t_start = time.time()
    for step in range(cfg.steps):
        c_g = model.coeffs(gxn_t, gyn_t)[:, 0, :]                            # (G, P)
        loss_data = ((c_g @ phi_train.T - h_obs) ** 2).mean() / h_var
        total = cfg.w_data * loss_data
        parts = {"data": float(loss_data.detach())}
        ramp = min(1.0, max(0.0, (step - cfg.warmup_steps) / max(cfg.ramp_steps, 1)))

        if cfg.physics and step >= cfg.warmup_steps:
            xn, yn = sample_in_quads(quads, td, cfg.n_colloc, rng)
            tc = rng.uniform(t_train[0], t_train[-1], cfg.n_colloc)
            rm, ru, rv = residuals(model, bathy, domain, torch.as_tensor(xn, dtype=torch.float32),
                                   torch.as_tensor(yn, dtype=torch.float32), tc)
            if cfg.mass_min_coast_dist > 0:
                r_i = np.rint((yn + 1.0) * 0.5 * (ny - 1)).astype(int)
                c_i = np.rint((xn + 1.0) * 0.5 * (nx - 1)).astype(int)
                keep = torch.as_tensor(dist_land[r_i, c_i] >= cfg.mass_min_coast_dist, dtype=torch.float32)
                loss_mass = (keep * rm ** 2).sum() / keep.sum().clamp(min=1.0)
            else:
                loss_mass = (rm ** 2).mean()
            loss_mom = 0.5 * ((ru ** 2).mean() + (rv ** 2).mean())
            k = rng.integers(0, len(cxn), cfg.n_coast)
            tb = rng.uniform(t_train[0], t_train[-1], cfg.n_coast)
            un = coast_normal_flow(model, *(torch.as_tensor(a[k], dtype=torch.float32)
                                            for a in (cxn, cyn, cnx, cny)), tb)
            loss_coast = (un ** 2).mean()
            total = total + ramp * (cfg.w_mass * loss_mass + cfg.w_mom * loss_mom
                                    + cfg.w_coast * loss_coast)
            parts.update(mass=float(loss_mass.detach()), mom=float(loss_mom.detach()),
                         coast=float(loss_coast.detach()))

        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            history["step"].append(step); history["total"].append(float(total.detach()))
            history["seconds"].append(time.time() - t_start)
            for k in ("data", "mass", "mom", "coast"):
                history[k].append(parts.get(k, float("nan")))
            if verbose:
                rmse_cm = 100.0 * np.sqrt(parts["data"] * h_var)
                extra = "".join(f" {k}={parts[k]:.3e}" for k in ("mass", "mom", "coast") if k in parts)
                print(f"  step {step:6d} total={float(total.detach()):.3e} gauge_rmse={rmse_cm:6.1f} cm{extra}"
                      f"  [{time.time() - t_start:6.0f} s]", flush=True)

    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "history": history,
                "gauge_idx": [int(i) for i in gauge_idx], "gauge_labels": labels}, ckpt_path)
    with open(ckpt_path.with_suffix(".history.json"), "w") as fh:
        json.dump({"config": asdict(cfg), "history": history}, fh, indent=1)
    if verbose:
        print(f"saved {ckpt_path}")
    return model, history


def load_model(ckpt_path: str | Path) -> tuple[HarmonicField, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**ck["config"])
    model = build_model(cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck
