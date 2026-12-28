"""Training loop for the physics-informed harmonic field and its data-only ablation.

Loss = w_data * (gauge sea-level misfit / variance)
     + w_mass * mean(mass residual^2) + w_mom * mean(momentum residuals^2)
     + w_coast * mean((velocity into the coast / 1 m/s)^2)      (w_coast = 0 by default)

The data term only ever uses SEA LEVEL at the gauge cells during the training
period. Collocation points are drawn continuously in space (inside fully wet
grid quads) and in time (within the training period), fresh every step.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import harmonics
from .data import TideData
from .geometry import (Bathymetry, Domain, coast_faces, distance_to_land, gauge_layout, ocean_quads,
                       sample_groups, sample_in_quads, wet_triples)
from .constants import CONSTITUENTS_DEG_PER_HOUR, DRAG_COEFF
from .model import HarmonicField
from .physics import coast_normal_flow, residuals

DRAG_RANGE = (DRAG_COEFF / 10.0, DRAG_COEFF * 10.0)   # bounds for a learned drag coefficient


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
    w_data: float = 10.0             # tuning round 3: 1 -> 10 took layout A from 0.257 to 0.237 m/s
    # Weights tuned on layout random:25:0 only (see tools/tune.py, outputs/tuning.md).
    # Mass is weighted very lightly on purpose: in the AMM15 truth (re-gridded from the
    # model's native rotated grid) inflow and outflow nearly cancel, so their ~8% error
    # becomes ~60% of the tidal rise and fall offshore (more near coasts); a strong mass
    # term pulls away from the truth (1e-4 and 1e-3 were worse); off is worse too (README).
    w_mass: float = 1e-5
    w_mom: float = 1e-1
    # The no-flow-into-land penalty is OFF by default: on the 1.5 km staircase
    # coastline its axis-aligned normals block flow along diagonal coasts and through
    # narrow channels (Little Russel peak 0.73 -> 1.33 m/s without it).
    w_coast: float = 0.0
    # Apply the mass equation only at points at least this many grid cells
    # from land (0 = everywhere): the truth's mass balance is worst next to coasts.
    mass_min_coast_dist: float = 0.0
    warmup_steps: int = 300          # data-only steps before physics switches on
    ramp_steps: int = 300            # physics weights ramp linearly from 0 to full
    hidden: int = 256
    n_layers: int = 4
    n_fourier: int = 64
    fourier_sigma: float = 2.0
    activation: str = "tanh"
    arch: str = "mlp"                # "mlp" or "modified" (gated MLP of Wang, Teng & Perdikaris 2021)
    # Residual-based adaptive sampling (RAD, Wu et al. 2023): this fraction of the
    # collocation points is drawn from a pool with probability ~ e^k / mean(e^k) + c,
    # e = momentum residual magnitude, refreshed every adapt_every steps (0 = off).
    adapt_frac: float = 0.0
    adapt_k: float = 1.0
    adapt_c: float = 1.0
    adapt_pool: int = 16384
    adapt_every: int = 250
    # L-BFGS polish after Adam, on a fixed set of collocation points (0 = off). Kept
    # only if it lowers the loss on a fresh, independent set of points.
    lbfgs_iters: int = 0             # outer iterations, each up to 20 loss evaluations
    lbfgs_colloc: int = 8192
    lbfgs_refresh: int = 12          # new collocation points (and a fresh L-BFGS) every this many outer iterations
    # Automatic balancing of momentum against the gauge data (grad-norm weighting,
    # "Expert's guide to training PINNs", Wang et al. 2023): every balance_every steps
    # w_mom moves towards |grad L_data| / |grad L_mom| (moving average balance_alpha),
    # clamped to [balance_min, balance_max]. Mass is never balanced: the truth data
    # violate it, so a balancer would push its weight up (see README).
    balance: str = "none"            # "none" or "gradnorm"
    balance_every: int = 100
    balance_alpha: float = 0.9
    balance_min: float = 0.02
    balance_max: float = 0.5
    fourier_sigma2: float = 5.0      # second, finer Fourier embedding (multi-scale features; 0 = off).
                                     # Chosen in tuning round 2 (overnight): 0.293 -> 0.257 m/s (layout A)
    region: str = "channel"          # which data set (see experiment.REGIONS)
    # Physics on a bigger box than the gauges and the scoring (e.g. "wide"): moves the
    # edge of the computation away from the area of interest. "" = same as region.
    # The gauges are chosen on `region` and must exist in the bigger grid.
    physics_region: str = ""
    drag: float = DRAG_COEFF         # bottom-drag coefficient (the start value if learn_drag)
    # Lessons from the grid solver (tidepinn/inverse.py), all 0 = off:
    mass_group: int = 0              # average the mass residual over groups of this many nearby points
    mass_radius: float = 1.5         # half-width of those groups, in grid cells
    w_smooth_h: float = 0.0          # roughness (second differences between cells) of sea level
    w_smooth_uv: float = 0.0         # the same for the currents
    w_amp: float = 0.0               # pull the mean flow and shallow-water constituents towards zero
    w_prior: float = 0.0             # pull the currents towards the grid solver's solution
    n_cells: int = 512               # cells (and wet triples) drawn per step for these four terms
    learn_drag: bool = False         # learn the bottom-drag coefficient (one number) with the network
    gauge_data: str = "model"        # "real": real gauges in the layout give OBSERVED sea level
    seed: int = 0
    log_every: int = 200
    threads: int = 0                 # 0 = PyTorch default


def grid_of(td: TideData) -> dict:
    """The grid a network was trained on: its inputs are positions normalised to it."""
    return {"lat0": float(td.lat[0]), "lat1": float(td.lat[-1]), "lon0": float(td.lon[0]),
            "lon1": float(td.lon[-1]), "ny": int(td.ocean.shape[0]), "nx": int(td.ocean.shape[1])}


def map_cells(src: TideData, idx, dst: TideData) -> np.ndarray:
    """Indices in `dst` of the cells `idx` of `src` (the same grid points on a bigger grid)."""
    key = {(round(float(a), 4), round(float(b), 4)): k for k, (a, b) in enumerate(zip(*dst.cell_latlon()))}
    lat, lon = src.cell_latlon(idx)
    out = [key.get((round(float(a), 4), round(float(b), 4))) for a, b in zip(lat, lon)]
    if any(k is None for k in out):
        raise ValueError("some cells are not sea cells of the bigger grid")
    return np.array(out, dtype=int)


def cell_norm(td: TideData, idx=None, grid: dict | None = None):
    """Normalised (xn, yn) of ocean-cell centres (grid-index based, matches Bathymetry).
    With `grid` (a network's training grid, see grid_of), the positions are expressed
    on that grid instead, e.g. to evaluate a network trained on a bigger box."""
    idx = np.arange(td.n_ocean) if idx is None else np.asarray(idx)
    ny, nx = td.ocean.shape
    if grid is None or grid == grid_of(td):
        return 2.0 * td.cols[idx] / (nx - 1) - 1.0, 2.0 * td.rows[idx] / (ny - 1) - 1.0
    lat, lon = td.cell_latlon(idx)
    col = np.rint((lon - grid["lon0"]) / (grid["lon1"] - grid["lon0"]) * (grid["nx"] - 1))
    row = np.rint((lat - grid["lat0"]) / (grid["lat1"] - grid["lat0"]) * (grid["ny"] - 1))
    return 2.0 * col / (grid["nx"] - 1) - 1.0, 2.0 * row / (grid["ny"] - 1) - 1.0


def build_model(cfg: TrainConfig) -> HarmonicField:
    return HarmonicField(harmonics.omegas_rad_per_hour(), hidden=cfg.hidden, n_layers=cfg.n_layers,
                         n_fourier=cfg.n_fourier, fourier_sigma=cfg.fourier_sigma,
                         activation=cfg.activation, seed=cfg.seed, arch=cfg.arch,
                         fourier_sigma2=cfg.fourier_sigma2)


def train(td: TideData, cfg: TrainConfig, ckpt_path: str | Path, verbose: bool = True):
    if cfg.mass_group > 1 and (cfg.adapt_frac > 0 or cfg.mass_min_coast_dist > 0):
        raise ValueError("mass_group cannot be combined with adapt_frac or mass_min_coast_dist")
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)          # noqa: E731

    gauge_td = td                                                   # gauges (and scoring) live here
    if cfg.physics_region and cfg.physics_region != cfg.region:
        from .experiment import load_region
        td = load_region(cfg.physics_region)                        # physics on the bigger grid
        if not np.array_equal(td.t_hours, gauge_td.t_hours) or td.t0 != gauge_td.t0:
            raise ValueError("physics_region must cover the same hours as region")
    domain = Domain.from_data(td)
    bathy = Bathymetry(td, domain)
    quads = ocean_quads(td)
    dist_land = distance_to_land(td)
    ny, nx = td.ocean.shape
    cxn, cyn, cnx, cny = coast_faces(td)
    train_mask, _ = td.time_split(cfg.split)
    t_train = td.t_hours[train_mask]

    gauge_idx, labels = gauge_layout(gauge_td, cfg.layout)
    if gauge_td is not td:
        g_src = gauge_idx
        gauge_idx = map_cells(gauge_td, gauge_idx, td)
        if not np.allclose(td.h[:, gauge_idx], gauge_td.h[:, g_src], atol=1e-3, equal_nan=True):
            raise ValueError("sea level at the gauges differs between the two regions")
    if cfg.gauge_data == "real":
        from .realgauges import inject
        td = inject(td, gauge_idx, labels, train_mask)              # observed sea level at real gauges
    gxn, gyn = cell_norm(td, gauge_idx)
    gxn_t, gyn_t = T(gxn), T(gyn)
    h_np = td.h[train_mask][:, gauge_idx].T.copy()                  # (G, T); NaN = no observation
    obs_ok = np.isfinite(h_np)
    h_obs = torch.as_tensor(np.nan_to_num(h_np))
    if obs_ok.all():
        h_var = float(h_obs.var())
        obs_w = None
    else:
        h_var = float(np.var(h_np[obs_ok], ddof=1))
        obs_w = T(obs_ok)

    model = build_model(cfg)
    phi_train, _ = model.time_basis(t_train)                        # (T, P)
    log_drag = torch.nn.Parameter(torch.tensor(math.log(cfg.drag))) if cfg.learn_drag else None

    def drag():
        if log_drag is None:
            return cfg.drag
        return torch.exp(log_drag).clamp(*DRAG_RANGE)

    opt = torch.optim.Adam(list(model.parameters()) + ([log_drag] if log_drag is not None else []), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps, eta_min=cfg.lr * cfg.lr_final_frac)

    def data_loss():
        err2 = (model.coeffs(gxn_t, gyn_t)[:, 0, :] @ phi_train.T - h_obs) ** 2
        return (err2.mean() if obs_w is None else (obs_w * err2).sum() / obs_w.sum()) / h_var

    def physics_losses(xn, yn, tc, coast_k, tb):
        rm, ru, rv = residuals(model, bathy, domain, T(xn), T(yn), tc, drag=drag())
        if cfg.mass_min_coast_dist > 0:
            r_i = np.rint((yn + 1.0) * 0.5 * (ny - 1)).astype(int)
            c_i = np.rint((xn + 1.0) * 0.5 * (nx - 1)).astype(int)
            keep = T(dist_land[r_i, c_i] >= cfg.mass_min_coast_dist)
            loss_mass = (keep * rm ** 2).sum() / keep.sum().clamp(min=1.0)
        elif cfg.mass_group > 1:
            loss_mass = (rm[:len(rm) // cfg.mass_group * cfg.mass_group].view(-1, cfg.mass_group).mean(1) ** 2).mean()
        else:
            loss_mass = (rm ** 2).mean()
        loss_mom = 0.5 * ((ru ** 2).mean() + (rv ** 2).mean())
        loss_coast = None
        if cfg.w_coast > 0:
            un = coast_normal_flow(model, *(T(a[coast_k]) for a in (cxn, cyn, cnx, cny)), tb)
            loss_coast = (un ** 2).mean()
        return loss_mass, loss_mom, loss_coast

    # --- terms on the grid cells (lessons from the grid solver) ---
    use_cells = max(cfg.w_smooth_h, cfg.w_smooth_uv, cfg.w_amp, cfg.w_prior) > 0
    if use_cells:
        from .inverse import SHALLOW, variational_inverse
        ax_t, ay_t = (T(a) for a in cell_norm(td))
        triples = torch.as_tensor(wet_triples(td))
        names = list(CONSTITUENTS_DEG_PER_HOUR)
        weak = [0] + [1 + i + k * len(names) for k in (0, 1) for i, n in enumerate(names) if n in SHALLOW]
        power = torch.full((model.n_coef,), 0.5)                    # time mean of cos^2 = 1/2
        power[0] = 1.0
        prior = None
        if cfg.w_prior > 0:
            sol = variational_inverse(td, gauge_idx, train_mask, harmonics.omegas_rad_per_hour())
            prior = T(np.stack(sol)[1:].transpose(2, 0, 1))         # (N, 2, 1+2K): currents only

    def cell_losses():
        loss = 0.0
        if max(cfg.w_smooth_h, cfg.w_smooth_uv) > 0:
            k = triples[torch.as_tensor(rng.integers(0, len(triples), cfg.n_cells))].T.reshape(-1)
            c = model.coeffs(ax_t[k], ay_t[k]).view(3, cfg.n_cells, 3, -1)
            rough = ((c[0] - 2.0 * c[1] + c[2]) ** 2 * power).sum(-1).mean(0)
            loss = loss + cfg.w_smooth_h * rough[0] + cfg.w_smooth_uv * (rough[1] + rough[2])
        if cfg.w_amp > 0 or prior is not None:
            k = torch.as_tensor(rng.integers(0, len(ax_t), cfg.n_cells))
            uv = model.coeffs(ax_t[k], ay_t[k])[:, 1:]
            if cfg.w_amp > 0:
                loss = loss + cfg.w_amp * (uv[..., weak] ** 2 * power[weak]).sum((1, 2)).mean()
            if prior is not None:
                loss = loss + cfg.w_prior * ((uv - prior[k]) ** 2 * power).sum((1, 2)).mean()
        return loss

    w_mom = [cfg.w_mom]                                             # mutable: may be balanced

    def total_loss(xn, yn, tc, coast_k, tb, ramp):
        loss_data = data_loss()
        total = cfg.w_data * loss_data
        parts = {"data": float(loss_data.detach())}
        if cfg.physics and ramp > 0:
            loss_mass, loss_mom, loss_coast = physics_losses(xn, yn, tc, coast_k, tb)
            total = total + ramp * (cfg.w_mass * loss_mass + w_mom[0] * loss_mom
                                    + (cfg.w_coast * loss_coast if loss_coast is not None else 0.0))
            if use_cells:
                loss_cells = cell_losses()
                total = total + ramp * loss_cells
                parts["cells"] = float(loss_cells.detach())
            parts.update(mass=float(loss_mass.detach()), mom=float(loss_mom.detach()), w_mom=w_mom[0],
                         coast=float(loss_coast.detach()) if loss_coast is not None else float("nan"))
        return total, parts

    def draw_points(n):
        if cfg.mass_group > 1:                                      # groups of nearby points at one time
            n = n // cfg.mass_group * cfg.mass_group
            xn, yn = sample_groups(quads, td, n // cfg.mass_group, cfg.mass_group, cfg.mass_radius, rng)
            tc = np.repeat(rng.uniform(t_train[0], t_train[-1], n // cfg.mass_group), cfg.mass_group)
        else:
            xn, yn = sample_in_quads(quads, td, n, rng)
            tc = rng.uniform(t_train[0], t_train[-1], n)
        coast_k = rng.integers(0, len(cxn), cfg.n_coast)
        tb = rng.uniform(t_train[0], t_train[-1], cfg.n_coast)
        return xn, yn, tc, coast_k, tb

    pool = None

    def refresh_pool():
        """RAD: momentum-residual magnitude on a big random pool -> sampling probabilities."""
        pxn, pyn = sample_in_quads(quads, td, cfg.adapt_pool, rng)
        pt = rng.uniform(t_train[0], t_train[-1], cfg.adapt_pool)
        e = []
        for i in range(0, cfg.adapt_pool, 4096):
            _, ru, rv = residuals(model, bathy, domain, T(pxn[i:i + 4096]), T(pyn[i:i + 4096]), pt[i:i + 4096],
                                  drag=drag())
            e.append(torch.sqrt(ru ** 2 + rv ** 2).detach().numpy())
        e = np.concatenate(e).astype(np.float64)
        w = np.minimum(e, np.percentile(e, 99)) ** cfg.adapt_k         # clip outliers
        p = w / w.mean() + cfg.adapt_c
        return pxn, pyn, pt, p / p.sum()

    def mix_adaptive(xn, yn, tc):
        if pool is None:
            return xn, yn, tc
        n_ad = int(round(cfg.adapt_frac * len(xn)))
        j = rng.choice(len(pool[3]), n_ad, p=pool[3])
        xn, yn, tc = xn.copy(), yn.copy(), tc.copy()
        xn[:n_ad], yn[:n_ad], tc[:n_ad] = pool[0][j], pool[1][j], pool[2][j]
        return xn, yn, tc

    history: dict[str, list] = {k: [] for k in ("step", "total", "data", "mass", "mom", "coast", "w_mom", "seconds")}
    if log_drag is not None:
        history["drag"] = []
    t_start = time.time()

    def log(step, total, parts, tag=""):
        history["step"].append(step); history["total"].append(float(total))
        history["seconds"].append(time.time() - t_start)
        for k in ("data", "mass", "mom", "coast", "w_mom"):
            history[k].append(parts.get(k, float("nan")))
        if log_drag is not None:
            history["drag"].append(float(drag()))
            parts = {**parts, "drag": float(drag())}
        if verbose:
            rmse_cm = 100.0 * np.sqrt(parts["data"] * h_var)
            extra = "".join(f" {k}={parts[k]:.3e}" for k in ("mass", "mom", "coast", "cells", "drag")
                            if k in parts and np.isfinite(parts[k]))
            if cfg.balance != "none" and "w_mom" in parts:
                extra += f" w_mom={parts['w_mom']:.3f}"
            print(f"  {tag}step {step:6d} total={float(total):.3e} gauge_rmse={rmse_cm:6.1f} cm{extra}"
                  f"  [{time.time() - t_start:6.0f} s]", flush=True)

    if verbose:
        mode = "PINN" if cfg.physics else "data-only"
        print(f"[{mode}] region={cfg.region}" + (f" physics on {cfg.physics_region} ({td.n_ocean} cells)"
              if gauge_td is not td else "") + f" layout={cfg.layout} gauges={len(gauge_idx)} "
              f"gauge_data={cfg.gauge_data} train hours={t_train.size} steps={cfg.steps} colloc={cfg.n_colloc}"
              + (f" adapt={cfg.adapt_frac}" if cfg.adapt_frac else "")
              + (f" lbfgs={cfg.lbfgs_iters}" if cfg.lbfgs_iters else ""))
    for step in range(cfg.steps):
        ramp = min(1.0, max(0.0, (step - cfg.warmup_steps) / max(cfg.ramp_steps, 1)))
        physics_on = cfg.physics and step >= cfg.warmup_steps
        if physics_on and cfg.adapt_frac > 0 and (step - cfg.warmup_steps) % cfg.adapt_every == 0:
            pool = refresh_pool()
        if physics_on:
            xn, yn, tc, coast_k, tb = draw_points(cfg.n_colloc)
            xn, yn, tc = mix_adaptive(xn, yn, tc)
            if (cfg.balance == "gradnorm" and step >= cfg.warmup_steps + cfg.ramp_steps
                    and (step - cfg.warmup_steps) % cfg.balance_every == 0):
                params = [q for q in model.parameters() if q.requires_grad]
                g_d = torch.autograd.grad(data_loss(), params, allow_unused=True)
                g_m = torch.autograd.grad(physics_losses(xn, yn, tc, coast_k, tb)[1], params, allow_unused=True)
                norm = lambda g: float(torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)))  # noqa: E731
                target = norm(g_d) / max(norm(g_m), 1e-12)
                w_new = cfg.balance_alpha * w_mom[0] + (1.0 - cfg.balance_alpha) * target
                w_mom[0] = float(np.clip(w_new, cfg.balance_min, cfg.balance_max))
            total, parts = total_loss(xn, yn, tc, coast_k, tb, ramp)
        else:
            total, parts = total_loss(None, None, None, None, None, 0.0)

        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)     # (the drag parameter is not clipped)
        opt.step()
        sched.step()
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            log(step, total.detach(), parts)

    if cfg.physics and cfg.lbfgs_iters > 0:
        check = draw_points(cfg.lbfgs_colloc)                       # independent points to judge the polish

        def check_loss():
            return float(total_loss(*check, 1.0)[0].detach())

        before = check_loss()
        backup = copy.deepcopy(model.state_dict())
        fixed = lb = None

        def closure():
            lb.zero_grad(set_to_none=True)
            loss, _ = total_loss(*fixed, 1.0)
            loss.backward()
            return loss

        for it in range(cfg.lbfgs_iters):
            if it % max(cfg.lbfgs_refresh, 1) == 0:                  # fresh points, fresh optimiser
                if cfg.adapt_frac > 0:
                    pool = refresh_pool()
                fixed = draw_points(cfg.lbfgs_colloc)
                fixed = (*mix_adaptive(*fixed[:3]), *fixed[3:])
                lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=20, history_size=100,
                                       line_search_fn="strong_wolfe")
            loss = lb.step(closure)
            if not torch.isfinite(loss):
                break
            if it % 5 == 0 or it == cfg.lbfgs_iters - 1:
                log(cfg.steps + it, loss.detach(), total_loss(*fixed, 1.0)[1], tag="L-BFGS ")
        finite = all(torch.isfinite(q).all() for q in model.parameters())
        after = check_loss() if finite else float("inf")
        kept = after < before
        if not kept:
            model.load_state_dict(backup)
        history["lbfgs"] = {"check_before": before, "check_after": after, "kept": kept}
        if verbose:
            print(f"  L-BFGS polish: loss on fresh points {before:.4e} -> {after:.4e} "
                  f"({'kept' if kept else 'reverted'})", flush=True)

    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.train_grid = grid_of(td)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "history": history,
                "gauge_idx": [int(i) for i in gauge_idx], "gauge_labels": labels,
                "grid": model.train_grid,
                "drag": float(drag()) if log_drag is not None else None}, ckpt_path)
    with open(ckpt_path.with_suffix(".history.json"), "w") as fh:
        json.dump({"config": asdict(cfg), "history": history}, fh, indent=1)
    if verbose:
        print(f"saved {ckpt_path}")
    return model, history


def load_model(ckpt_path: str | Path) -> tuple[HarmonicField, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # settings added after a checkpoint was written were off when it was trained,
    # whatever their default is today
    cfg = TrainConfig(**{"fourier_sigma2": 0.0, **ck["config"]})
    model = build_model(cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    model.train_grid = ck.get("grid")                # None for older checkpoints: trained on the region grid
    return model, ck
