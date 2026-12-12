# CoST-Diff TimeGeo baseline

This implementation is independent of the SignalingTraj TimeGeo adapter. It fits from the CoST-Diff training split only, using station coordinates, training-derived station popularity and per-trajectory home proxies, and positive inter-event gaps grouped into 10-minute time-of-day bins. Generation uses an EPR-style exploration probability (`rho=0.6`, `gamma=0.41`) modulated by the fitted daily activity rhythm, distance-ranked exploration (`alpha=1.86`), preferential returns to visited stations, and increased home returns at night. Generated trajectory counts and lengths follow the training-only length histogram.

The CoST-Diff split adapter does not retain weekday or user-level home labels. In this implementation, home is approximated as the most visited station in each training user-day trajectory, and weekday-specific rhythms are unavailable. This is a documented paper-inspired adaptation, not an official reproduction of the full TimeGeo framework.

Run from the repository root:

```bash
python3 CoST-Diff_exp/baselines/timegeo/run_timegeo.py --operator operator0 --seed 42
```

Requires Python, NumPy, prepared CoST-Diff train/holdout splits, and station index, area-code, and coordinate maps. Run artifacts and the existing baseline evaluation report are written under `runs/`.
