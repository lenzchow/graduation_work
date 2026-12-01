# TimeGeo

This directory contains the TimeGeo implementation and its SignalingTraj runner.

- Implementation: [timegeo.py](timegeo.py)
- The model implementation is extracted from the baseline source supplied by the user and is adapted here for SignalingTraj.
- Original source header attribution is preserved in the file.
- `run_timegeo.py` fits aggregate station popularity and weekly activity rhythm from the SignalingTraj training split, generates synthetic population traces, and resamples them to the training-derived length histogram.
- User IDs are used only to assemble training user-day sequences; generation is not conditioned on them.
- The run writes model statistics, generated releases, metadata, and privacy reports through the common SignalingTraj baseline interface.

Run from the repository root:

```bash
python SignalingTraj_exp/baselines/TimeGeo/run_timegeo.py --operator operator0 --seed 42
```

Or run the selected baselines using `SignalingTraj_exp/baselines/run_baselines.sh`.
