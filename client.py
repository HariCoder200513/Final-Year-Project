import argparse
import json
import os
import pickle
from datetime import datetime

import flwr as fl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import SplineTransformer, StandardScaler


class ProstateCancerModel(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))


def preprocess_data(X_df: pd.DataFrame, spline: SplineTransformer = None, scaler: StandardScaler = None, fit: bool = True):
    age = X_df["age"].values.reshape(-1, 1)
    psa = X_df["PSA"].values.reshape(-1, 1)
    pv = X_df["PV"].values.reshape(-1, 1)
    pirads = X_df["PIRADS"].values.reshape(-1, 1)
    ari = X_df["5ARI"].values.reshape(-1, 1)

    if fit:
        spline = SplineTransformer(degree=3, n_knots=5)
        psa_spline = spline.fit_transform(psa)
    else:
        psa_spline = spline.transform(psa)

    X_processed = np.hstack([age, psa_spline, pv, pirads, ari])

    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_processed)
    else:
        X_scaled = scaler.transform(X_processed)
    return X_scaled, spline, scaler


def load_hospital_data(hospital_id: str, data_path: str = "data/data.pkl"):
    with open(data_path, "rb") as f:
        dataset = pickle.load(f)

    if hospital_id not in dataset:
        raise ValueError(f"Hospital '{hospital_id}' not found. Available: {list(dataset.keys())}")

    df = pd.DataFrame(dataset[hospital_id])
    if df["sig_cancer"].nunique() < 2:
        raise ValueError(f"Hospital '{hospital_id}' has no class variation in sig_cancer.")

    X = df.drop(columns=["sig_cancer"])
    y = df["sig_cancer"].astype(int).values
    X_scaled, spline, scaler = preprocess_data(X, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1),
    )
    test_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1),
    )

    return train_dataset, test_dataset, X_train.shape[1], {"spline": spline, "scaler": scaler}


def evaluate_model(model: nn.Module, dataset: torch.utils.data.TensorDataset, device: torch.device):
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)
    model.eval()
    y_true = []
    y_prob = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pred = model(x).cpu().numpy().flatten()
            y_prob.extend(pred.tolist())
            y_true.extend(y.numpy().flatten().tolist())
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_eval": int(len(y_true)),
        "y_true": y_true.tolist(),
        "y_prob": y_prob.tolist(),
        "y_pred": y_pred.tolist(),
    }


class HospitalClient(fl.client.NumPyClient):
    def __init__(self, hospital_id: str, mode: str):
        self.hospital_id = hospital_id
        self.mode = mode
        self.train_dataset, self.test_dataset, self.input_dim, self.preprocessors = load_hospital_data(hospital_id)
        self.model = ProstateCancerModel(self.input_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.round_idx = 0
        self.eval_history = []

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.round_idx += 1

        if self.mode == "free_rider":
            return self.get_parameters(config={}), 0, {
                "hospital": self.hospital_id,
                "mode": self.mode,
                "free_rider": True,
            }

        epochs = int(config.get("epochs", 5))
        lr = float(config.get("lr", 1e-3))
        batch_size = int(config.get("batch_size", 32))
        train_loader = torch.utils.data.DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCELoss()
        self.model.train()

        for _ in range(epochs):
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                out = self.model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()

        return self.get_parameters(config={}), len(self.train_dataset), {
            "hospital": self.hospital_id,
            "mode": self.mode,
            "free_rider": False,
        }

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        metrics = evaluate_model(self.model, self.test_dataset, self.device)
        self.eval_history.append(
            {
                "round": self.round_idx,
                "auc": metrics["auc"],
                "accuracy": metrics["accuracy"],
                "n_eval": metrics["n_eval"],
                "timestamp": datetime.now().isoformat(),
            }
        )
        return 0.0, len(self.test_dataset), {
            "hospital": self.hospital_id,
            "mode": self.mode,
            "free_rider": self.mode == "free_rider",
            "auc": metrics["auc"],
            "accuracy": metrics["accuracy"],
        }

    def save_results(self, out_dir: str = "client_results"):
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_path = os.path.join(out_dir, f"{self.hospital_id}_{self.mode}_{stamp}.json")
        payload = {
            "hospital": self.hospital_id,
            "mode": self.mode,
            "eval_history": self.eval_history,
        }
        with open(result_path, "w") as f:
            json.dump(payload, f, indent=2)

        if self.eval_history:
            rounds = [p["round"] for p in self.eval_history]
            aucs = [p["auc"] for p in self.eval_history]
            accs = [p["accuracy"] for p in self.eval_history]
            plt.figure(figsize=(8, 4))
            plt.plot(rounds, aucs, marker="o", label="AUC")
            plt.plot(rounds, accs, marker="o", label="Accuracy")
            plt.xlabel("Round")
            plt.ylabel("Score")
            plt.ylim(0.0, 1.0)
            plt.title(f"{self.hospital_id} ({self.mode})")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"{self.hospital_id}_{self.mode}_{stamp}.png"), dpi=300)
            plt.close()


def run_local_training(hospital_id: str, out_dir: str = "local_results"):
    train_dataset, test_dataset, input_dim, _ = load_hospital_data(hospital_id)
    model = ProstateCancerModel(input_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()
    model.train()
    for _ in range(50):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

    metrics = evaluate_model(model, test_dataset, device)
    os.makedirs(out_dir, exist_ok=True)
    y_true = np.asarray(metrics["y_true"])
    y_prob = np.asarray(metrics["y_prob"])
    y_pred = np.asarray(metrics["y_pred"])
    cm = confusion_matrix(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    output = {
        "hospital": hospital_id,
        "mode": "local",
        "metrics": {k: v for k, v in metrics.items() if k not in {"y_true", "y_prob", "y_pred"}},
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(out_dir, f"{hospital_id}_local.json"), "w") as f:
        json.dump(output, f, indent=2)
    torch.save(model.state_dict(), os.path.join(out_dir, f"{hospital_id}_local_model.pth"))

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, label=f"AUC={metrics['auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"ROC - {hospital_id}")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=plt.gca(), colorbar=False)
    plt.title(f"Confusion Matrix - {hospital_id}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{hospital_id}_local_visualization.png"), dpi=300)
    plt.close()

    print(json.dumps(output, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Unified hospital client: local/federated/free-rider")
    parser.add_argument("--hospital", required=True, help="Hospital ID from data/data.pkl")
    parser.add_argument(
        "--mode",
        default="federated",
        choices=["local", "federated", "free_rider"],
        help="local: standalone training, federated: contribute updates, free_rider: evaluate only",
    )
    parser.add_argument("--server", default="localhost:8080")
    args = parser.parse_args()

    if args.mode == "local":
        run_local_training(args.hospital)
        return

    client = HospitalClient(args.hospital, args.mode)
    try:
        try:
            fl.client.start_client(server_address=args.server, client=client.to_client())
        except AttributeError:
            fl.client.start_numpy_client(server_address=args.server, client=client)
    finally:
        client.save_results(out_dir="client_results")


if __name__ == "__main__":
    main()
