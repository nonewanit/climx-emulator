"""Rollout error-accumulation profile: base vs commutativity-regularized.

The Phase C stability analysis (WorldModelEmulator.rollout_profile) run over
the SSP370 holdout window (2081-…) with the SAME real warm start for both
models, producing comparable per-day rollout RMSE curves. With commutativity
regularization (arXiv:2605.08856) the CR curve should stay flatter — that is
the whole point of the method — even if the holdout nNSE move is small.

Run (after scripts/worldmodel_cr.py):
  python scripts/worldmodel_profile_compare.py \
      --ckpt-a results/models/worldmodel_local/worldmodel.ckpt --name-a base \
      --ckpt-b results/models/worldmodel_cr/worldmodel_cr.ckpt  --name-b cr \
      --days 730
Outputs:
  results/profiles/<out>.npz  (days + per-day rollout/one-step RMSE per model)
  + a printed milestone table (30 / 90 / 180 / 365 / <days>-day mean RMSE)
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

import climx_project  # noqa: F401  (vendor + env + compat patches)
from climx_project import paths, preprocess
from climx_project.models.worldmodel import WorldModelEmulator, _to_numpy_per_scenario

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("worldmodel_profile_compare")

# noleap daily-grid index of 2081-01-01 within a 2015-2100 scenario
HOLDOUT_START = (2081 - 2015) * 365


def load_emulator(ckpt: str) -> WorldModelEmulator:
    em = WorldModelEmulator(dict(n_in=22, n_out=7))   # placeholder params;
    em.load(ckpt)                                     # load() rebuilds from file
    return em


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--name-a", default="base")
    ap.add_argument("--ckpt-b", default=None)
    ap.add_argument("--name-b", default="cr")
    ap.add_argument("--days", type=int, default=730,
                    help="profile horizon (holdout days from 2081-01-01)")
    ap.add_argument("--scenario", default="ssp370")
    ap.add_argument("--out", default="cr_vs_base")
    args = ap.parse_args()

    pre = preprocess.load_preprocessed()
    X_train, y_train = pre["X_train"], pre["y_train"]

    profs = {}
    names = [args.name_a] + ([args.name_b] if args.ckpt_b else [])
    ckpts = [args.ckpt_a] + ([args.ckpt_b] if args.ckpt_b else [])

    # Identical profile window + warm start for every model: day 0 of the
    # profile is 2081-01-01; X and y are ALIGNED slices starting there (the
    # same convention as RolloutMonitor), and the tau real days BEFORE the
    # window (index < HOLDOUT_START) seed the rollout via init_state.
    # The 8-day head buffer makes that slice safe for any tau <= 7.
    # NOTE: list-select ([scen], not scalar) — scalar .sel drops the dim and
    # _to_numpy_per_scenario needs it.
    head = 8
    X_sl = X_train.sel(forcing_scenario=[args.scenario]).isel(
        time=slice(HOLDOUT_START - head, HOLDOUT_START - head + head + args.days))
    y_sl = y_train.sel(forcing_scenario=[args.scenario]).isel(
        time=slice(HOLDOUT_START - head, HOLDOUT_START - head + head + args.days))
    xs = _to_numpy_per_scenario(X_sl)[args.scenario]
    ys = _to_numpy_per_scenario(y_sl)[args.scenario]
    X_p = np.ascontiguousarray(xs[head:head + args.days])
    y_p = np.ascontiguousarray(ys[head:head + args.days])

    for name, ckpt in zip(names, ckpts):
        em = load_emulator(ckpt)
        tau = int(em.model.tau)
        init = np.ascontiguousarray(ys[head - tau:head])   # real warm start
        logger.info("[%s] profiling %d rollout days from %s 2081-01-01 "
                    "(warm start: %d real days)", name, args.days,
                    args.scenario, tau)
        profs[name] = em.rollout_profile(X_p, y_p, horizon_days=args.days,
                                         init_state=init)

    out_dir = Path(paths.RESULTS_DIR) / "profiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.out}.npz"
    payload = {}
    for name, p in profs.items():
        payload[f"{name}_days"] = p["days"]
        payload[f"{name}_rollout_rmse"] = p["rollout_rmse"]
        payload[f"{name}_one_step_rmse"] = p["one_step_rmse"]
    np.savez_compressed(out_path, **payload)
    logger.info("saved %s", out_path)

    # Milestone table: mean rollout RMSE over day windows.
    edges = [0, 30, 90, 180, 365, args.days]
    rows = []
    for name in names:
        r = profs[name]["rollout_rmse"]
        rows.append([name] + [float(np.mean(r[a:b]))
                              for a, b in zip(edges, edges[1:])]
                    + [float(np.mean(r)), float(np.max(r))])
    header = (f"{'model':<10} | {'1-30d':>7} {'31-90d':>7} {'91-180d':>8} "
              f"{'181-365d':>9} {'366-{:d}d'.format(args.days):>9} "
              f"{'mean':>7} {'max':>7}")
    logger.info("rollout RMSE (anomaly-space, all 7 vars):\n%s\n%s",
                header,
                "\n".join(f"{r[0]:<10} | " + " ".join(f"{v:7.4f}" for v in r[1:])
                          for r in rows))

    meta = {"checkpoints": dict(zip(names, ckpts)), "scenario": args.scenario,
            "days": args.days, "warm_start": "real (tau days before 2081)",
            "milestones_days": edges[1:], "table": rows}
    with open(out_dir / f"{args.out}.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
