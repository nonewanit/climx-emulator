"""Lite-grid run of the daily analog emulator (arsen123, session 9, MIT).

Vendored source: third_party/analog/demo_workflow9.py (the notebook's own
lite walkthrough, unmodified). This driver executes the notebook's §2/§4
protocol on the cluster's lite data:

  fit   on historical (1961+) + ssp126 + ssp585        (ssp370 EXCLUDED)
  val   generate ssp370 realizations -> score against REAL ssp370 indices
        (the honest local proof that the paradigm works)
  sub   generate ssp245 realizations -> debug submission parquet
        (organizer-supported nearest-neighbor lite->native replication)

The lite diagnostic metric is NOT the native rnNSE — it scores majority-land
12x18 blocks. The native v7 (0.10015 public) uses 160 members + two-timescale
response + seasonal precip quantile mapping; this 4-member lite baseline is
its intentionally-inexpensive proof-of-concept.

Run:  python scripts/analog_lite_demo.py [--members 4]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "analog"))
from demo_workflow9 import fit, infer, load, locate, official_indices, score, write_submission  # noqa: E402

COLS = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL',
        'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--base", default=None,
                    help="lite data dir (default: CLIMX_LITE or data/lite)")
    ap.add_argument("--skip-submission", action="store_true")
    args = ap.parse_args()

    if args.base:
        import os
        os.environ["CLIMX_LITE"] = args.base
    base = locate()
    print(f"[1/5] lite data: {base}", flush=True)

    print("[2/5] fit on hist + ssp126 + ssp585 (ssp370 excluded) ...", flush=True)
    model = fit(base, ["ssp126", "ssp585"])

    print(f"[3/5] generate ssp370 realizations (members={args.members}) ...", flush=True)
    target = load(base, "ssp370")
    pred = infer(model, target, members=args.members)
    truth = official_indices(target, model["historical"])
    s, per = score(truth, pred)
    print(f"LITE DIAGNOSTIC rnNSE (ssp370, {args.members} members): {s:.5f}", flush=True)
    for k in COLS:
        print(f"  {k:7s} {per[k]:+.4f}", flush=True)

    if not args.skip_submission:
        print(f"[4/5] generate ssp245 debug submission ...", flush=True)
        sub_target = load(base, "ssp245")
        sub_pred = infer(model, sub_target, members=args.members)
        out = Path("results/submissions/submission_analog_lite.parquet")
        out.parent.mkdir(parents=True, exist_ok=True)
        rep = write_submission(sub_pred, str(out))
        print(f"  wrote {rep}", flush=True)
        from climx_project import submission as csub
        print("[5/5] parquet verification:", csub.verify_parquet(out), flush=True)


if __name__ == "__main__":
    main()
