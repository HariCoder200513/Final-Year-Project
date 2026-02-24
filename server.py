import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import flwr as fl
import matplotlib.pyplot as plt
import numpy as np
from flwr.common import Metrics, Parameters
from flwr.server import ServerConfig
from flwr.server.strategy.fedavg import FedAvg


history = {
    "rounds": [],
    "avg_auc": [],
    "contributors": [],
    "free_riders": [],
    "hospitals": {},
}


def aggregate_eval_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    if not metrics:
        return {}

    aucs = [m["auc"] for _, m in metrics if "auc" in m]
    contributors = [m for n, m in metrics if n > 0 and not m.get("free_rider", False)]
    free_riders = [m for _, m in metrics if m.get("free_rider", False)]

    if aucs:
        history["rounds"].append(len(history["rounds"]) + 1)
        history["avg_auc"].append(float(np.mean(aucs)))
        history["contributors"].append(len(contributors))
        history["free_riders"].append(len(free_riders))

        for _, m in metrics:
            hospital = m.get("hospital")
            if not hospital or "auc" not in m:
                continue
            if hospital not in history["hospitals"]:
                history["hospitals"][hospital] = {
                    "auc": [],
                    "mode": m.get("mode", "unknown"),
                }
            history["hospitals"][hospital]["auc"].append(float(m["auc"]))

    return {
        "auc": float(np.mean(aucs)) if aucs else 0.0,
        "contributors": len(contributors),
        "free_riders": len(free_riders),
    }


class FedAvgWithFreeRiders(FedAvg):
    def aggregate_fit(
        self,
        server_round: int,
        results,
        failures,
    ) -> Tuple[Optional[Parameters], Dict[str, float]]:
        # Flower passes (client_proxy, FitRes); keep only contributors
        valid_results = [
            (client_proxy, fit_res)
            for client_proxy, fit_res in results
            if fit_res.num_examples > 0 and not fit_res.metrics.get("free_rider", False)
        ]
        if not valid_results:
            return None, {}
        return super().aggregate_fit(server_round, valid_results, failures)


def save_outputs(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    history_path = os.path.join(out_dir, f"server_history_{ts}.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    if history["rounds"]:
        plt.plot(history["rounds"], history["avg_auc"], marker="o")
        plt.xlabel("Round")
        plt.ylabel("Average AUC")
        plt.title("Global Evaluation")
        plt.grid(alpha=0.3)
        plt.ylim(0.0, 1.0)
    else:
        plt.text(0.5, 0.5, "No evaluation rounds recorded", ha="center", va="center")
        plt.axis("off")

    plt.subplot(1, 2, 2)
    if history["rounds"]:
        x = np.arange(len(history["rounds"]))
        w = 0.4
        plt.bar(x - w / 2, history["contributors"], width=w, label="Contributors")
        plt.bar(x + w / 2, history["free_riders"], width=w, label="Free-riders")
        plt.xticks(x, history["rounds"])
        plt.xlabel("Round")
        plt.ylabel("Clients")
        plt.title("Participation")
        plt.legend()
    else:
        plt.text(0.5, 0.5, "No participation data", ha="center", va="center")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"server_plot_{ts}.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(10, 5))
    if history["hospitals"]:
        for hospital, values in sorted(history["hospitals"].items()):
            y = values["auc"]
            x = list(range(1, len(y) + 1))
            plt.plot(x, y, marker="o", label=f"{hospital} ({values.get('mode', 'unknown')})")
        plt.xlabel("Evaluation Index")
        plt.ylabel("AUC")
        plt.title("Per-Hospital AUC Trends")
        plt.ylim(0.0, 1.0)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8, loc="best")
    else:
        plt.text(0.5, 0.5, "No hospital metrics recorded", ha="center", va="center")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"server_hospitals_{ts}.png"), dpi=300)
    plt.close()

    print(f"Saved: {history_path}")


def main():
    parser = argparse.ArgumentParser(description="Federated server with contributor/free-rider support")
    parser.add_argument("--address", default="0.0.0.0:8080")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--min-fit-clients", type=int, default=2)
    parser.add_argument("--min-eval-clients", type=int, default=2)
    parser.add_argument("--min-available-clients", type=int, default=2)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    strategy = FedAvgWithFreeRiders(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.min_fit_clients,
        min_evaluate_clients=args.min_eval_clients,
        min_available_clients=args.min_available_clients,
        evaluate_metrics_aggregation_fn=aggregate_eval_metrics,
        on_fit_config_fn=lambda _: {"epochs": 5, "lr": 1e-3, "batch_size": 32},
    )

    try:
        fl.server.start_server(
            server_address=args.address,
            config=ServerConfig(num_rounds=args.rounds),
            strategy=strategy,
        )
    finally:
        save_outputs(args.out)


if __name__ == "__main__":
    main()
