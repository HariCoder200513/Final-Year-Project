# Federated Learning, Free-Riding, and Local Training for Prostate Cancer Prediction

This project supports three techniques:
- Local training (single hospital only)
- Federated learning (hospital contributes updates)
- Free-riding (hospital uses global model without contributing updates)

It also includes a paper-style offline benchmark pipeline for Local vs FL vs FR comparisons.

## Project Files

- `client.py`: unified client (`--mode local|federated|free_rider`)
- `server.py`: Flower server with contributor/free-rider-aware aggregation
- `run_all_client.py`: launch many clients in one mode
- `paper_reproduction.py`: offline Local/FL/FR comparison + charts

## Requirements

Python environment with at least:
- `flwr`
- `torch`
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `seaborn`

Dataset expected at:
- `data/data.pkl`

## 1) Local Training

Runs only on one hospital; no server required.

```bash
cd /home/hari/Desktop/Real
python client.py --hospital Germany1 --mode local
```

### Outputs

Folder: `local_results/`
- `<hospital>_local.json`
- `<hospital>_local_model.pth`
- `<hospital>_local_visualization.png` (ROC + confusion matrix)

## 2) Federated Learning (Contributing Clients)

### Start server

```bash
cd /home/hari/Desktop/Real
python server.py \
  --rounds 20 \
  --min-fit-clients 2 \
  --min-eval-clients 2 \
  --min-available-clients 2 \
  --out results
```

### Start contributor clients (new terminals)

```bash
python client.py --hospital Germany1 --mode federated --server localhost:8080
python client.py --hospital Spain --mode federated --server localhost:8080
```

### Server outputs

Folder: `results/`
- `server_history_<timestamp>.json`
- `server_plot_<timestamp>.png` (global AUC + participation)
- `server_hospitals_<timestamp>.png` (per-hospital AUC trends)

### Client outputs

Folder: `client_results/`
- `<hospital>_federated_<timestamp>.json`
- `<hospital>_federated_<timestamp>.png` (round-wise AUC/accuracy)

## 3) Free-Riding

Free-rider clients connect to the same server and evaluate global model updates without contributing local training updates.

```bash
cd /home/hari/Desktop/Real
python client.py --hospital UK --mode free_rider --server localhost:8080
python client.py --hospital Italy --mode free_rider --server localhost:8080
```

### Outputs

Folder: `client_results/`
- `<hospital>_free_rider_<timestamp>.json`
- `<hospital>_free_rider_<timestamp>.png`

Server metrics/plots are included in the same `results/` output as federated clients.

## 4) Launch Many Clients Automatically

All valid hospitals as contributors:

```bash
cd /home/hari/Desktop/Real
python run_all_client.py --mode federated --server localhost:8080
```

All valid hospitals as free-riders:

```bash
python run_all_client.py --mode free_rider --server localhost:8080
```

## 5) Offline Paper-Style Comparison (Local vs FL vs FR)

This does not require a running Flower server; it runs simulations and generates comparison CSV/plots.

### Smoke run

```bash
cd /home/hari/Desktop/Real
python paper_reproduction.py \
  --matrix-reps 2 \
  --size-reps 2 \
  --fed-rounds 3 \
  --local-epochs 5 \
  --max-size 60 \
  --step 20 \
  --out paper_results_smoke
```

### 100-round comparison chart run

```bash
python paper_reproduction.py \
  --matrix-reps 2 \
  --size-reps 2 \
  --fed-rounds 100 \
  --local-epochs 5 \
  --max-size 60 \
  --step 20 \
  --out paper_results_100rounds
```

### Main outputs in `--out` folder

Core:
- `local_cross_eval_matrix.csv`
- `local_cross_eval_matrix.png`
- `multi_hospital_diagonal.csv`
- `multi_hospital_diagonal.png`
- `av_metrics_summary.csv`

Strategy comparison (Local vs FL vs FR):
- `strategy_comparison_by_hospital.csv`
- `strategy_comparison_by_hospital.png`
- `strategy_comparison_overall.csv`
- `strategy_comparison_overall.png`

Size-sweep:
- `size_sweep_results.csv`
- `size_sweep_curves.png`
- `size_sweep_differences.csv`
- `size_sweep_strategy_long.csv`
- `size_sweep_strategy_boxplot.png`

## 6) Interpretation Quick Guide

- `local_cross_eval_matrix.png`: row model trained on hospital A, tested on hospital B.
  - Diagonal = local-only baseline per hospital.
  - Off-diagonal = cross-hospital generalization.
- `strategy_comparison_by_hospital.png`: direct Local vs FL vs FR AUC comparison per hospital.
- `strategy_comparison_overall.png`: mean AUC over all hospitals by strategy.
- `size_sweep_curves.png`: how strategy performance changes as local training size grows.

## Notes

- Flower currently prints deprecation warnings for `start_server/start_client`; runs remain functional.
- Current default data filter in `paper_reproduction.py` excludes `Turkey` and `Finland` unless `--include-turkey-finland` is passed.
