# server.py
from flwr.server import start_server, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.common import Metrics
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Dict, Optional

# Global variables to track performance
global_rounds = []
global_avg_auc = []
hospital_metrics = {}

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate metrics from all clients"""
    if not metrics:
        return {}
    
    # Extract AUC values (metrics is list of (num_examples, metrics_dict))
    aucs = [m["auc"] for _, m in metrics if "auc" in m]
    
    if aucs:
        avg_auc = sum(aucs) / len(aucs)
        global_rounds.append(len(global_rounds) + 1)
        global_avg_auc.append(avg_auc)
        
        # Store individual hospital metrics
        for _, m in metrics:
            if "hospital" in m and "auc" in m:
                hospital = m["hospital"]
                if hospital not in hospital_metrics:
                    hospital_metrics[hospital] = []
                hospital_metrics[hospital].append(m["auc"])
        
        print(f"Round {len(global_rounds)} | Average AUC: {avg_auc:.4f}")
        return {"auc": avg_auc}
    
    return {}

def plot_performance():
    """Plot model performance across rounds"""
    if not global_rounds:
        print("No data to plot")
        return
        
    plt.figure(figsize=(12, 6))
    
    # Plot global performance
    plt.subplot(1, 2, 1)
    plt.plot(global_rounds, global_avg_auc, 'b-', label='Global Average AUC', marker='o')
    plt.xlabel('Training Round')
    plt.ylabel('AUC')
    plt.title('Federated Model Performance')
    plt.grid(True)
    plt.legend()
    
    # Plot hospital-specific performance
    plt.subplot(1, 2, 2)
    for hospital, aucs in hospital_metrics.items():
        plt.plot(range(1, len(aucs)+1), aucs, label=hospital, marker='o')
    plt.xlabel('Training Round')
    plt.ylabel('AUC')
    plt.title('Hospital-Specific Performance')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('federated_performance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Performance plot saved to federated_performance.png")

if __name__ == "__main__":
    # Define strategy
    strategy = FedAvg(
        fraction_fit=1.0,  # Sample 100% of available clients for training
        fraction_evaluate=1.0,  # Sample 100% for evaluation
        min_fit_clients=2,  # Minimum number of clients for training
        min_evaluate_clients=2,  # Minimum for evaluation
        min_available_clients=2,  # Wait for at least 2 clients
        evaluate_metrics_aggregation_fn=weighted_average,  # Custom aggregation
    )
    
    # Create ServerConfig object (not dict!)
    config = ServerConfig(num_rounds=10)
    
    # Start server
    start_server(
        server_address="0.0.0.0:8080",
        config=config,  # Pass ServerConfig object
        strategy=strategy,
    )
    
    # Plot after training completes
    plot_performance()