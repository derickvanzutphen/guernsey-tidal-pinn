#!/usr/bin/env python3
"""Overnight experiments in one command, in numbered tuning rounds.

Round 2 (outputs/night): tune -> real gauges -> uncertainty -> gauge placement ->
rerun everything -> report. Round 3 (outputs/night3, the default): tune -> rerun -> report.

    ./run_night.sh 14:30                        # normal use: stops starting runs in time for 14:30
    python tools/night_run.py --deadline 14:30  # the same, without the sleep protection
    python tools/night_run.py --dry-run         # print the plan and time estimates, run nothing
    python tools/night_run.py --only report     # rebuild the report from finished runs
    python tools/night_run.py --round 2 ...     # an earlier round (its own folder and rules)

Rules of the game (so nobody, human or AI, tunes by eye):
  * Every decision below is a rule written in this file BEFORE any result is seen.
  * Settings are tuned on ONE layout (25 random gauges, "A") and scored on Oct-Dec 2025
    only; everything else (other layouts, real gauges, the wider area) uses them frozen.
  * Finished runs are never repeated: run the command again and it resumes.
  * A run that would not finish before the deadline is skipped, and the report says so.

Output: outputs/<round folder>/REPORT.md (summary), .../<stage>/<run>/ (one folder per
run: job.json, train.log, model.pt, result.json), .../night.log (every decision).
A rerun that does not finish in one night carries on the next time; the published
models are replaced only when every rerun has finished.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
NIGHT = Path("outputs") / "night"
PY = sys.executable
QUICK: dict | None = None      # --quick: tiny runs to test the whole pipeline (separate folder)
QUICK_SETTINGS = {"steps": 120, "warmup_steps": 40, "ramp_steps": 40, "adapt_pool": 4096, "adapt_every": 40,
                  "lbfgs_colloc": 2048, "lbfgs_refresh": 1, "balance_every": 20}


def sfx() -> str:
    return "_quick" if QUICK else ""

# ----------------------------------------------------------------------------------
# Pre-registered plan and decision rules
# ----------------------------------------------------------------------------------
TUNE_LAYOUT = "random:25:0"
LESSONS = {"drag": 0.0035, "mass_group": 4, "w_mass": 3e-5, "w_smooth_h": 100.0, "w_smooth_uv": 0.3,
           "w_amp": 0.1, "w_data": 10.0}
ROUNDS = {
    # Round 2 (Dec 2026): techniques from the PINN literature. Its starting point had a
    # single Fourier scale (fourier_sigma2 = 0, the default at the time).
    "2": {"dir": "night", "base": {"fourier_sigma2": 0.0}, "log_prefix": "night: ", "log_kw": {},
          "noise": 0.008,     # m/s: spread of three network seeds (0.289-0.298)
          "stages": ["tune", "real", "ensemble", "placement", "final"],
          "candidates": {
              "rad": {"adapt_frac": 1.0, "adapt_k": 1.0, "adapt_c": 1.0, "adapt_pool": 32768, "adapt_every": 250},
              "lbfgs": {"lbfgs_iters": 50, "lbfgs_colloc": 8192, "lbfgs_refresh": 12},
              "balance": {"balance": "gradnorm"},
              "multiscale": {"fourier_sigma2": 5.0},
          }},
    # Round 3: lessons from the grid solver (tidepinn/inverse.py), which solves the same
    # problem in seconds and so could be tuned on ten other gauge layouts. Its weights are
    # translated to the PINN's loss (whose momentum weight is 0.1 instead of 1).
    "3": {"dir": "night3", "base": {}, "log_prefix": "round 3: ", "log_kw": {"fourier_sigma2": 5.0},
          "noise": 0.009,     # m/s: spread of three network seeds (0.257-0.266)
          "stages": ["tune", "final"],
          "candidates": {
              # more friction, and water conserved on average over small blocks, not at single points
              "solver_physics": {"drag": 0.0035, "mass_group": 4, "w_mass": 3e-5},
              # smooth sea level; mean flow and shallow-water constituents held near zero
              "solver_smoothness": {"w_smooth_h": 100.0, "w_smooth_uv": 0.3, "w_amp": 0.1},
              "trust_gauges": {"w_data": 10.0},
              "all_lessons": dict(LESSONS),
              # the same, starting from the belief that the grid solver is roughly right
              "lessons_plus_solver": {**LESSONS, "w_prior": 0.1},
              # physics on the wider box: the open edge moves away from the Alderney Race
              "wide_physics": {"physics_region": "wide", "n_colloc": 3000},
              "longer": {"steps": 12000},                  # physics loss still falling at 6,000
          }},
}
# TrainConfig defaults as they were during those rounds, where they have changed since
OLD_DEFAULTS = {"w_data": 1.0}
CURRENT_ROUND = "3"
R = ROUNDS[CURRENT_ROUND]
NOISE = R["noise"]
CANDIDATES = R["candidates"]
ST_PETER_PORT = "pt:49.455:-2.528"
FINAL_LAYOUTS = ["harbours", "random:10:0", "random:25:0", "random:25:1", "random:25:2", "random:50:0"]
EXTRA_SEEDS = [1, 2]            # extra network seeds on the tuning layout
N_HARBOURS, N_REAL = 5, 3


def peak_score(sites: dict) -> float:
    """1 = every channel peak exactly right; over- and under-shooting both cost."""
    if not sites:
        return float("nan")                              # a region without named channels
    return sum(1.0 - abs(1.0 - p / t) for t, p in sites.values()) / len(sites)


PEAK_STEP = 0.05   # a "clear" change in the channel-peak score


def helps(c: dict, base: dict) -> bool:
    """A change helps if the current error drops by more than seed noise, or if it is
    no worse (within half the noise) and the channel peaks get clearly closer (+0.05).
    Either way it must not make the channel peaks clearly worse (-0.05): the point of
    tuning is stronger, more accurate peaks, not a lower average bought with weaker ones."""
    dv, dp = c["vec"] - base["vec"], c["peak"] - base["peak"]
    if dp <= -PEAK_STEP:
        return False
    return dv <= -NOISE or (dv <= NOISE / 2 and dp >= PEAK_STEP)


def cost_factor(cfg: dict) -> float:
    """Rough cost relative to a plain 6,000-step run (used for time estimates and to
    prefer the cheaper of two equally good settings)."""
    from dataclasses import asdict
    from tidepinn.train import TrainConfig
    d = TrainConfig()
    cfg = {**asdict(d), **cfg}
    f = cfg.get("steps", d.steps) / d.steps
    f *= cfg.get("n_colloc", d.n_colloc) / d.n_colloc          # the physics points dominate the cost
    f *= 2.0 if cfg.get("fourier_sigma2", 0) > 0 else 1.0
    f *= 1.3 if cfg.get("arch", "mlp") == "modified" else 1.0
    f *= 1.1 if cfg.get("adapt_frac", 0) > 0 else 1.0
    f *= 1.05 if cfg.get("balance", "none") != "none" else 1.0
    n_lb = cfg.get("lbfgs_iters", 0)
    if n_lb:   # ~25 loss evaluations per outer iteration, each on lbfgs_colloc points
        f += n_lb * 25 * cfg.get("lbfgs_colloc", 8192) / d.n_colloc / d.steps
    return f


# ----------------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------------
def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M}] {msg}"
    print(line, flush=True)
    NIGHT.mkdir(parents=True, exist_ok=True)
    with open(NIGHT / "night.log", "a") as fh:
        fh.write(line + "\n")


def load_state() -> dict:
    p = NIGHT / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"skipped": [], "notes": []}


def save_state(state: dict) -> None:
    NIGHT.mkdir(parents=True, exist_ok=True)
    (NIGHT / "state.json").write_text(json.dumps(state, indent=2))


def mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 99.0


def tag(spec: str) -> str:
    from tidepinn.experiment import layout_tag
    return layout_tag(spec)


# ----------------------------------------------------------------------------------
# Jobs: one training run + scoring, executed in its own process
# ----------------------------------------------------------------------------------
def make_job(stage: str, name: str, changes: dict, layout: str, region: str = "channel",
             gauge_data: str = "model", seed: int = 0, heldout_from: str | None = None) -> dict:
    cfg = {**OLD_DEFAULTS, **R["base"], **changes, "layout": layout, "region": region, "gauge_data": gauge_data, "seed": seed,
           "log_every": 500}
    if QUICK:
        cfg.update(QUICK)
        if changes.get("lbfgs_iters"):
            cfg["lbfgs_iters"] = 2
    return {"stage": stage, "name": name, "dir": str(NIGHT / stage / name), "config": cfg,
            "heldout_from": heldout_from}


def result_of(job: dict) -> dict | None:
    d = Path(job["dir"])
    if not (d / "result.json").exists() or not (d / "job.json").exists():
        return None
    same = lambda c: {k: v for k, v in {**OLD_DEFAULTS, **c}.items() if k != "threads"}          # noqa: E731
    if same(json.loads((d / "job.json").read_text())["config"]) != same(job["config"]):
        return None                                      # same name, different settings: rerun
    return json.loads((d / "result.json").read_text())


class Clock:
    def __init__(self, deadline: dt.datetime | None, reserve_min: float):
        self.deadline, self.reserve = deadline, reserve_min
        self.speed: dict[int, list[float]] = {}           # threads -> minutes per unit cost

    def minutes_per_unit(self, threads: int) -> float:
        meas = self.speed.get(threads)
        if meas:
            return sorted(meas)[len(meas) // 2]
        return {8: 25.0, 4: 40.0}.get(threads, 25.0 * 8 / max(threads, 1))   # measured on this laptop (Dec 2026)

    def estimate(self, job: dict, threads: int) -> float:
        return self.minutes_per_unit(threads) * cost_factor(job["config"]) + 2.0   # + scoring

    def fits(self, minutes: float) -> bool:
        if self.deadline is None:
            return True
        return dt.datetime.now() + dt.timedelta(minutes=minutes + self.reserve) <= self.deadline

    def learn(self, res: dict) -> None:
        th = res["job"]["config"].get("threads", 8)
        self.speed.setdefault(th, []).append(res["minutes"] / cost_factor(res["job"]["config"]))


def run_jobs(jobs: list[dict], clock: Clock, parallel: int, state: dict, all_or_nothing: bool = False) -> list[dict]:
    """Run jobs (up to `parallel` at once); returns the results that exist afterwards."""
    cores = os.cpu_count() or 8
    todo = [j for j in jobs if result_of(j) is None]
    if all_or_nothing and todo:
        width = min(parallel, len(todo))
        total = sum(clock.estimate(j, cores // width) for j in todo) / width
        if not clock.fits(total):
            log(f"  skipping all {len(todo)} runs of this stage: about {total:.0f} min needed, not enough time")
            state["skipped"] += [j["name"] for j in todo]
            return [r for r in (result_of(j) for j in jobs) if r]
    running: list[tuple[subprocess.Popen, dict, float]] = []
    queue = list(todo)
    while queue or running:
        width = max(1, min(parallel, len(queue) + len(running)))
        threads = max(1, cores // width)
        while queue and len(running) < width:
            if running and mem_available_gb() < 1.5:
                break                                    # not enough memory for another run yet
            job = queue.pop(0)
            est = clock.estimate(job, threads)
            if not clock.fits(est):
                log(f"  skip {job['name']}: needs ~{est:.0f} min, would pass the deadline")
                state["skipped"].append(job["name"])
                continue
            job["config"]["threads"] = threads
            d = Path(job["dir"]); d.mkdir(parents=True, exist_ok=True)
            (d / "job.json").write_text(json.dumps(job, indent=2))
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
            fh = open(d / "train.log", "w")
            p = subprocess.Popen([PY, __file__, "--worker", str(d / "job.json")], stdout=fh,
                                 stderr=subprocess.STDOUT, env=env)
            running.append((p, job, time.time()))
            log(f"  start {job['stage']}/{job['name']} ({threads} threads, ~{est:.0f} min)")
        time.sleep(10)
        for item in list(running):
            p, job, t0 = item
            if p.poll() is None:
                continue
            running.remove(item)
            res = result_of(job) if p.returncode == 0 else None
            if res:
                clock.learn(res)
                m = res["metrics"]
                log(f"  done  {job['name']} in {res['minutes']:.0f} min: current error "
                    f"{m.get('vector_rmse_ms', float('nan')):.3f} m/s")
            else:
                log(f"  FAILED {job['name']} (exit {p.returncode}); see {job['dir']}/train.log")
                state["skipped"].append(job["name"] + " (failed)")
        save_state(state)
    return [r for r in (result_of(j) for j in jobs) if r]


def worker(job_path: str) -> None:
    import numpy as np
    from tidepinn import experiment, harmonics
    from tidepinn.geometry import gauge_layout
    from tidepinn.train import TrainConfig, train
    job = json.loads(Path(job_path).read_text())
    cfg = TrainConfig(**job["config"])
    td = experiment.load_region(cfg.region)
    d = Path(job["dir"])
    t0 = time.time()
    model, hist = train(td, cfg, d / "model.pt")
    coefs = experiment.pinn_coefs(model, td)
    res = {"job": job, "minutes": (time.time() - t0) / 60.0,
           "metrics": experiment.score(td, coefs, cfg.layout, cfg.split), "lbfgs": hist.get("lbfgs")}
    if job.get("heldout_from"):        # leave-one-out: skill at the gauge that was left out
        train_m, test_m = td.time_split(cfg.split)
        g_full, lab_full = gauge_layout(td, job["heldout_from"])
        g_in, _ = gauge_layout(td, cfg.layout)
        k, lab = [(g, l) for g, l in zip(g_full, lab_full) if g not in set(g_in)][0]
        obs_td = td
        if cfg.gauge_data == "real" and lab.startswith("real:"):
            from tidepinn.realgauges import inject
            obs_td = inject(td, [k], [lab], train_m)
        obs = obs_td.h[test_m, k].astype(float)
        pred = harmonics.predict(coefs[0][:, [k]], td.t_hours[test_m], harmonics.omegas_rad_per_hour())[:, 0]
        ok = np.isfinite(obs)
        res["heldout"] = {"label": lab, "cell": int(k), "hours": int(ok.sum()),
                          "rmse_m": float(np.sqrt(np.mean((pred[ok] - obs[ok]) ** 2))),
                          "corr": float(np.corrcoef(pred[ok], obs[ok])[0, 1])}
    (d / "result.json").write_text(json.dumps(res, indent=2))


# ----------------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------------
def summarise(res: dict) -> dict:
    m = res["metrics"]
    sites = {k: (v["peak_speed_true_ms"], v["peak_speed_pred_ms"]) for k, v in m["sites"].items()}
    return {"vec": m["vector_rmse_ms"], "peak": peak_score(sites), "sites": sites,
            "h": m["h_rmse_ungauged_m"], "speed": m["speed_rmse_ms"], "minutes": res["minutes"]}


def stage_tune(clock, parallel, state) -> dict | None:
    """Returns the chosen changes, or None while some tuning runs are still to do."""
    log(f"STAGE tune (round {CURRENT_ROUND}): one change at a time on layout A, scored on Oct-Dec 2025")
    base_path = NIGHT / "tune" / "base.json"          # frozen at first use: later installs must not move it
    if base_path.exists():
        base = json.loads(base_path.read_text())
    elif QUICK or R["base"]:   # the published model is not the starting point: train it
        r = run_jobs([make_job("tune", "current_settings", {}, TUNE_LAYOUT)], clock, parallel, state)
        if not r:
            log("  the reference run did not finish: no decision yet"); return None
        base = summarise(r[0])
    else:
        base_m = json.loads((Path("outputs") / tag(TUNE_LAYOUT) / "metrics.json").read_text())["PINN (physics-informed)"]
        base = summarise({"metrics": base_m, "minutes": float("nan")})
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.write_text(json.dumps(base, indent=2))
    log(f"  current settings: current error {base['vec']:.3f} m/s, peak score {base['peak']:.3f}")
    jobs = [make_job("tune", n, ch, TUNE_LAYOUT) for n, ch in CANDIDATES.items()]
    results = {r["job"]["name"]: summarise(r) for r in run_jobs(jobs, clock, parallel, state)}
    missing = [n for n in CANDIDATES if n not in results]
    if missing:
        log(f"  still to run: {', '.join(missing)}; no decision until every candidate has run "
            "(run the same command again to continue)")
        return None
    helpful = [n for n in CANDIDATES if helps(results[n], base)]
    log("  helped: " + (", ".join(helpful) if helpful else "nothing"))
    if len(helpful) >= 2:
        combo = {k: v for n in helpful for k, v in CANDIDATES[n].items()}
        r = run_jobs([make_job("tune", "combo", combo, TUNE_LAYOUT)], clock, parallel, state)
        if not r:
            log("  the combination run did not finish: no decision yet (run the same command again)")
            return None
        results["combo"] = summarise(r[0])
        if helps(results["combo"], base):
            helpful.append("combo")
    changes_of = {**CANDIDATES, "combo": {k: v for n in helpful if n != "combo" for k, v in CANDIDATES[n].items()}}
    chosen = "current settings"
    if helpful:
        best = min(helpful, key=lambda n: results[n]["vec"])
        # prefer a cheaper setting that is as good (within the noise)
        cheaper = [n for n in helpful if cost_factor(changes_of[n]) < cost_factor(changes_of[best])
                   and results[n]["vec"] <= results[best]["vec"] + NOISE / 2]
        chosen = min(cheaper, key=lambda n: cost_factor(changes_of[n])) if cheaper else best
    changes = changes_of.get(chosen, {})
    log(f"  DECISION: {chosen} {changes if changes else ''}")
    out = {"chosen": chosen, "changes": changes, "base": base, "results": results}
    (NIGHT / "chosen_config.json").write_text(json.dumps(out, indent=2))
    if QUICK:
        return changes
    # add the runs to the public tuning log, in the same format as tools/tune.py
    log_path = Path("outputs") / "tuning_log.jsonl"
    have = {json.loads(l)["name"] for l in log_path.read_text().splitlines() if l.strip()} if log_path.exists() else set()
    with open(log_path, "a") as fh:
        for n, r in results.items():
            name = f"{R['log_prefix']}{n}" + (" (CHOSEN)" if n == chosen else "")
            if any(h.startswith(f"{R['log_prefix']}{n}") for h in have):
                continue
            kw = {"w_mom": 0.1, "w_coast": 0.0, "steps": 6000, **R["log_kw"], **changes_of[n]}
            fh.write(json.dumps({"name": name, "kw": kw,
                                 "minutes": round(r["minutes"], 1), "h_rmse_ungauged_m": round(r["h"], 4),
                                 "vector_rmse_ms": round(r["vec"], 4), "speed_rmse_ms": round(r["speed"], 4),
                                 "sites": {k: [round(t, 2), round(p, 2)] for k, (t, p) in r["sites"].items()}}) + "\n")
    subprocess.run([PY, "tools/tune.py", "--table"], stdout=subprocess.DEVNULL)
    return changes


def stage_real(changes, clock, parallel, state) -> None:
    log("STAGE real gauges (wider area): real vs model inputs, + St Peter Port, leave-one-out")
    jobs = [make_job("real", "real_gauges_model_data", changes, "real", "wide", "model"),
            make_job("real", "real_gauges_real_data", changes, "real", "wide", "real"),
            make_job("real", "real_gauges_plus_st_peter_port", changes, f"real+{ST_PETER_PORT}", "wide", "real")]
    jobs += [make_job("real", f"leave_out_real_{k}", changes, f"real~{k}", "wide", "real",
                      seed=10 + k, heldout_from="real") for k in range(N_REAL)]
    run_jobs(jobs, clock, parallel, state)


def harbours_reference(changes) -> dict | None:
    """All five harbours with the SAME settings as the ensemble and placement runs.
    Not needed when the settings are unchanged: the published harbours run is that run."""
    return make_job("reference", "harbours_all", changes, "harbours") if (changes or QUICK) else None


def ensemble_cmd() -> list[str]:
    cmd = [PY, "10_ensemble_uncertainty.py", "--members", str(NIGHT / "ensemble" / "*" / "model.pt"),
           "--base-layout", "harbours", "--tag", "harbours" + sfx()]
    ref = NIGHT / "reference" / "harbours_all" / "result.json"
    return cmd + (["--full-result", str(ref)] if ref.exists() else [])


def stage_ensemble(changes, clock, parallel, state) -> None:
    log("STAGE uncertainty: leave-one-harbour-out ensemble (5 networks) + all-harbours reference")
    jobs = [make_job("ensemble", f"harbours_without_{k}", changes, f"harbours~{k}", seed=100 + k,
                     heldout_from="harbours") for k in range(N_HARBOURS)]
    ref = harbours_reference(changes)
    res = run_jobs(jobs + ([ref] if ref else []), clock, parallel, state)
    if sum(1 for r in res if r["job"]["stage"] == "ensemble") >= 3:
        subprocess.run(ensemble_cmd(), check=False)


def stage_placement(changes, clock, parallel, state) -> None:
    log("STAGE gauge placement: new coastal gauges chosen by the ensemble vs the same number at random")
    p = Path("outputs") / f"uncertainty_harbours{sfx()}.json"
    if not p.exists():
        log("  no uncertainty map (ensemble did not finish): skipped"); state["skipped"].append("placement")
        return
    plc = json.loads(p.read_text())["placement"]
    spec = lambda pts: "harbours+" + "+".join(f"pt:{la:.4f}:{lo:.4f}" for la, lo in pts)   # noqa: E731
    jobs = [make_job("placement", "harbours_plus_chosen", changes, spec(plc["chosen"])),
            make_job("placement", "harbours_plus_random_a", changes, spec(plc["random"][0])),
            make_job("placement", "harbours_plus_random_b", changes, spec(plc["random"][1]))]
    run_jobs(jobs, clock, parallel, state)


def stage_final(changes, clock, parallel, state) -> bool:
    log("STAGE rerun the six published layouts (+2 seeds) with the chosen settings")
    if not changes and not R["base"]:
        log("  settings unchanged: the published results already use them; nothing to rerun")
        return False
    if state.get("installed"):
        log("  already rerun and installed"); return True
    jobs = [make_job("final", tag(L), changes, L) for L in FINAL_LAYOUTS]
    jobs += [make_job("final", f"{tag(TUNE_LAYOUT)}_seed{s}", changes, TUNE_LAYOUT, seed=s) for s in EXTRA_SEEDS]
    res = run_jobs(jobs, clock, parallel, state)     # whatever fits tonight; the rest next time
    if len(res) < len(jobs):
        log(f"  {len(res)} of {len(jobs)} reruns finished: run the same command again to continue "
            "(published results unchanged until all are done)")
        return False
    for j in jobs:                                       # install: replace the published models
        L = j["config"]["layout"]; s = j["config"]["seed"]
        root = NIGHT / "installed" if QUICK else Path("outputs")     # --quick never touches results
        dst = root / tag(L) / ("pinn.pt" if s == 0 else f"pinn_seed{s}.pt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(j["dir"]) / "model.pt", dst)
        shutil.copy(Path(j["dir"]) / "model.history.json", dst.with_suffix(".history.json"))
    state["installed"] = True
    log("  installed the new models into outputs/<layout>/")
    return True


def stage_report(state) -> None:
    log("REPORT: tables, figures, demo")
    steps = []
    if state.get("installed") and not QUICK:
        steps += [["04_evaluate.py"], ["06_test_next_year.py"]]
        steps += [["05_make_figures.py", "--layout", L] for L in FINAL_LAYOUTS]
        steps += [["07_summary_figure.py"], ["09_make_demo.py"]]
    if list((NIGHT / "ensemble").glob("*/result.json")):
        steps.append(ensemble_cmd()[1:])
    if list((NIGHT / "real").glob("*/result.json")):
        steps.append(["11_real_gauges_experiment.py", "--runs", str(NIGHT / "real"),
                      "--tag", "real_gauges_experiment" + sfx()])
    for s in steps:
        r = subprocess.run([PY, *s], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log(f"  {' '.join(s)}: {'ok' if r.returncode == 0 else 'FAILED'}")
        if r.returncode:
            (NIGHT / f"failed_{Path(s[0]).stem}.log").write_text(r.stdout)
    write_report(state)


def write_report(state) -> None:
    L = [f"# Night run report, tuning round {CURRENT_ROUND}" + (" (QUICK TEST: tiny runs, numbers meaningless)" if QUICK else ""), "",
         f"Written {dt.datetime.now():%Y-%m-%d %H:%M}. Progress log: `{NIGHT / 'night.log'}`.", ""]
    cc = NIGHT / "chosen_config.json"
    if cc.exists():
        c = json.loads(cc.read_text())
        b = c["base"]
        L += ["## 1. Tuning (layout A, Oct-Dec 2025)", "",
              f"Rule: a change helps if the current error drops by at least {NOISE} m/s (the seed noise), "
              "or stays within half that and the channel-peak score rises by 0.05; and it never counts if the "
              "peak score falls by 0.05 or more.", "",
              "| Run | Current error (m/s) | Peak score (1 = perfect) | Minutes | Helps? |", "|---|---|---|---|---|",
              f"| current settings | {b['vec']:.3f} | {b['peak']:.3f} | - | (reference) |"]
        for n, r in c["results"].items():
            L.append(f"| {n} | {r['vec']:.3f} | {r['peak']:.3f} | {r['minutes']:.0f} | {'yes' if helps(r, b) else 'no'} |")
        L += ["", f"**Decision: {c['chosen']}** {json.dumps(c['changes']) if c['changes'] else ''}", ""]
    for name, title, own in ((f"real_gauges_experiment{sfx()}.md", "## 2. Real tide gauges", "real"),
                             (f"uncertainty_harbours{sfx()}.md", "## 3. Uncertainty (model risk)", "ensemble")):
        p = Path("outputs") / name
        if p.exists() and own in R["stages"] and (NIGHT / own).exists():   # only this round's own results
            L += [title, "", p.read_text().split("\n", 1)[1].strip(), ""]
    pl = sorted((NIGHT / "placement").glob("*/result.json"))
    if pl:
        L += ["## 4. Where to put new tide gauges", "", "| Layout | Current error (m/s) | Sea level error (m) |", "|---|---|---|"]
        ref = NIGHT / "reference" / "harbours_all" / "result.json"
        hb = Path("outputs") / "harbours" / "metrics.json"
        if ref.exists():
            m = json.loads(ref.read_text())["metrics"]
        elif hb.exists() and not QUICK:
            m = json.loads(hb.read_text())["PINN (physics-informed)"]
        else:
            m = None
        if m:
            L.append(f"| 5 harbours only (same settings) | {m['vector_rmse_ms']:.3f} | {m['h_rmse_ungauged_m']:.3f} |")
        for p in pl:
            m = json.loads(p.read_text())["metrics"]
            L.append(f"| {p.parent.name.replace('_', ' ')} | {m['vector_rmse_ms']:.3f} | {m['h_rmse_ungauged_m']:.3f} |")
        L.append("")
    L += ["## 5. Published results", "",
          (f"Rerun with the chosen settings; test install in `{NIGHT / 'installed'}`." if state.get("installed") and QUICK
           else "Rerun with the chosen settings and installed: see `outputs/results.md` and `outputs/results_2026.md`."
           if state.get("installed") else
           f"Rerun in progress: {len(list((NIGHT / 'final').glob('*/result.json')))} of "
           f"{len(FINAL_LAYOUTS) + len(EXTRA_SEEDS)} runs finished; run the same command again to continue. "
           "Published results unchanged until all have finished." if (NIGHT / "final").exists() else
           "Not rerun (settings unchanged, or not enough time): published results unchanged."), ""]
    if state.get("skipped"):
        L += ["## Skipped or failed", "", *[f"* {s}" for s in state["skipped"]], ""]
    (NIGHT / "REPORT.md").write_text("\n".join(L))
    log(f"  wrote {NIGHT / 'REPORT.md'}")


# ----------------------------------------------------------------------------------
def parse_deadline(s: str | None) -> dt.datetime | None:
    if not s or s == "none":
        return None
    hh, mm = map(int, s.split(":"))
    now = dt.datetime.now()
    d = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return d if d > now else d + dt.timedelta(days=1)


def main():
    global NIGHT, QUICK, R, NOISE, CANDIDATES, CURRENT_ROUND
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deadline", help="HH:MM: start no run that would end after this (next occurrence)")
    ap.add_argument("--reserve", type=float, default=30.0, help="minutes kept free for the report (default 30)")
    ap.add_argument("--parallel", type=int, default=2, help="runs at once (default 2: ~20%% faster on 8 cores)")
    ap.add_argument("--only", choices=["tune", "real", "ensemble", "placement", "final", "report"])
    ap.add_argument("--round", default=CURRENT_ROUND, choices=sorted(ROUNDS), help="tuning round (default: latest)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny runs (~20 min) to check everything works; "
                    "writes to outputs/night_quick and never touches real results")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker)

    CURRENT_ROUND = args.round
    R = ROUNDS[CURRENT_ROUND]
    NOISE, CANDIDATES = R["noise"], R["candidates"]
    NIGHT = Path("outputs") / R["dir"]
    if args.quick:
        NIGHT, QUICK = Path("outputs") / "night_quick", dict(QUICK_SETTINGS)
    deadline = parse_deadline(args.deadline)
    clock = Clock(deadline, args.reserve)
    state = load_state()
    state["skipped"] = []
    if args.dry_run:
        total = 0.0
        print(f"round {CURRENT_ROUND} -> {NIGHT}; deadline: {deadline or 'none'}; {args.parallel} runs at a time")
        sizes = {"tune": len(CANDIDATES) + 1, "real": 3 + N_REAL, "ensemble": N_HARBOURS, "placement": 3,
                 "final": len(FINAL_LAYOUTS) + len(EXTRA_SEEDS)}
        plan = [(st, sizes[st]) for st in R["stages"]]
        for stage, n in plan:
            minutes = n * clock.estimate(make_job(stage, "x", {}, TUNE_LAYOUT), 8 // args.parallel) / args.parallel
            total += minutes
            print(f"  {stage:10s} {n:2d} runs  ~{minutes / 60:.1f} h (with the current settings)")
        print(f"  total ~{total / 60:.1f} h + report; tuning candidates cost extra: "
              + ", ".join(f"{n} x{cost_factor(c):.1f}" for n, c in CANDIDATES.items()))
        return
    log(f"night run started (round {CURRENT_ROUND}); deadline {deadline or 'none'}; {args.parallel} runs at a time")
    only = args.only
    changes = {}
    wants = lambda st: st in R["stages"] and only in (None, st)        # noqa: E731
    changes = None
    if wants("tune"):
        changes = stage_tune(clock, args.parallel, state)
    elif (NIGHT / "chosen_config.json").exists():
        changes = json.loads((NIGHT / "chosen_config.json").read_text())["changes"]
    if changes is None and any(wants(st) for st in ("real", "ensemble", "placement", "final")):
        log("  no settings chosen yet: later stages wait")
        changes = {} if only else None
    if changes is not None and wants("real"):
        stage_real(changes, clock, args.parallel, state)
    if changes is not None and wants("ensemble"):
        stage_ensemble(changes, clock, args.parallel, state)
    if changes is not None and wants("placement"):
        stage_placement(changes, clock, args.parallel, state)
    if changes is not None and wants("final") and (NIGHT / "chosen_config.json").exists():
        stage_final(changes, clock, args.parallel, state)
    save_state(state)
    if only in (None, "report"):
        stage_report(state)
    log("night run finished")


if __name__ == "__main__":
    main()
