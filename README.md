# Privacy-Preserving Short-Term Traffic Prediction with Federated Learning

Code and results for the MSc dissertation *Privacy-Preserving Short-Term Traffic Prediction: A Comparison of Centralised and Federated Learning with Gated Recurrent Units on the METR-LA Benchmark*, by Adarsha Kunwar, University of the West of Scotland (2026).

The project compares four ways of training the same GRU traffic-speed forecaster on the public METR-LA dataset (207 highway sensors, Los Angeles):

| Set-up | What it means |
| --- | --- |
| Centralised GRU | All sensor data pooled in one place |
| FedAvg GRU (IID) | 10 clients with randomly assigned sensors; only model weights are shared |
| FedAvg GRU (non-IID) | 10 clients formed by location (k-means on latitude/longitude) |
| Local-only GRU | Each non-IID client trains alone, with no sharing |

A per-sensor historical average is used as the baseline. Errors (MAE, RMSE, MAPE) are reported at 15, 30 and 60 minutes over three seeds, with Wilcoxon signed-rank tests.

## Files

| File | Purpose |
| --- | --- |
| `convert_metr_la.py` | Converts the original `metr-la.h5` file into `metr_la.npz` |
| `fl_traffic.py` | Main experiment: data preparation, GRU model, FedAvg, training and evaluation |
| `analyse.py` | Summary tables, gaps against the centralised model, Wilcoxon tests, per-client results |
| `results/full_history/` | Results with the full training period |
| `results/history_14_days/` | Results when every client has only 14 days of history |

## How to run

Python 3.10 or later. Works on Google Colab.

```bash
pip install -r requirements.txt

# 1. Get the data: metr-la.h5 and graph_sensor_locations.csv from the DCRNN repository
#    https://github.com/liyaguang/DCRNN  (Li et al., 2018)
python convert_metr_la.py metr-la.h5 metr_la.npz

# 2. Main experiment (about 7 minutes per set-up and seed on two CPU cores)
python fl_traffic.py --data metr_la.npz --locs graph_sensor_locations.csv --out results/full_history

# 3. Limited-history test
python fl_traffic.py --data metr_la.npz --locs graph_sensor_locations.csv \
    --train_days 14 --setups central noniid local --out results/history_14_days

# 4. Summaries and statistical tests
python analyse.py results/full_history
python analyse.py results/history_14_days
```

Add `--quick` to step 2 for a two-minute check that everything runs.

## Main results (60-minute horizon, mean of 3 seeds)

| Set-up | MAE (mph) | Data or updates sent |
| --- | --- | --- |
| Historical average | 4.193 | none |
| Centralised GRU | 3.948 | 19.9 MB raw data |
| FedAvg GRU (IID) | 4.003 | 44.7 MB model updates |
| FedAvg GRU (non-IID) | 4.008 | 44.7 MB model updates |
| Local-only GRU | 3.985 | none |

## Data

METR-LA was released by Li et al. (2018), *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting*, ICLR. The dataset is not included here; download it from the DCRNN repository.
