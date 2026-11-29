# MoveSim
Codes for paper in KDD'20 (AI for COVID-19): Learning to Simulate Human Mobility

## Datasets

* **GeoLife**: This GPS trajectory dataset was collected by the MSRA GeoLife project with 182 users in a period of over five years.  
  * Link: https://www.microsoft.com/en-us/download/details.aspx?id=52367&from=https%3A%2F%2Fresearch.microsoft.com%2Fen-us%2Fdownloads%2Fb16d359d-d164-469e-9fd4-daa38f2b2e13%2F

## Requirements

* **Python 3.6**
* **PyTorch >= 1.0**
* Numpy
* Scipy

## SignalingTraj baseline adapter

`run_movesim.py` adapts the supplied generator and discriminator to SignalingTraj user-day splits. It builds transition and geographic inputs from `train.csv` and `base_station_train.csv`, trains only on training trajectories, and uses `holdout.csv` only for the exact output-length histogram. Generated trajectories are resampled to that histogram and written in the shared SignalingTraj privacy-evaluation format. Source user IDs are not saved or used to condition generation.

From the repository root:

```bash
python SignalingTraj_exp/baselines/MoveSim/run_movesim.py --operator operator0 --seed 42 --epochs 10 --batch-size 32 --device auto
```

The common launcher also supports `BASELINES=markov timegeo movesim` and `OPERATORS="operator0 operator1 operator3"`. Checkpoints, adaptation data, generated releases, and evaluation reports remain local and must not be committed.

## Usage

Original upstream GeoLife entry point:

`python main.py --pretrain --data=geolife`

Evaluation with generated data:

`python evaluation.py`
