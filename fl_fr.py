# fl_server_with_free_riders.py
from flwr.server import start_server, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.common import Metrics, Parameters
from typing import List, Tuple, Dict, Optional, Callable
import matplotlib.pyplot as plt
import numpy as np
import json
import os
from datetime import datetime

# Global tracking
history = {
    'rounds': [],
    'avg_auc': [],
    'contributing_clients': [],
    'free_riders': [],
    'hospital_metrics': {}
}


def weighted_average_with_free_riders(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """
    Aggregate metrics handling both contributing clients and free-riders.
    
    Free-riders send num_examples=0 in fit(), so we filter them out
    for aggregation but track their evaluation metrics.
    """
    if not metrics:
        return {}
    
    # Separate contributors from free-riders
    contributors = [(n, m) for n, m in metrics if n > 0]
    free_riders = [(n, m) for n, m in metrics if n == 0 or m.get('free_rider', False)]
    
    # Aggregate AUC from evaluation (includes both types)
    aucs = [m["auc"] for _, m in metrics if "auc" in m]
    hospitals = [m.get("hospital", "unknown") for _, m in metrics if "auc" in m]
    
    if aucs:
        avg_auc = sum(aucs) / len(aucs)
        history['rounds'].append(len(history['rounds']) + 1)
        history['avg_auc'].append(avg_auc)
        history['contributing_clients'].append(len(contributors))
        history['free_riders'].append(len(free_riders))
        
        # Track per-hospital metrics
        for _, m in metrics:
            if "hospital" in m and "auc" in m:
                hosp = m["hospital"]
                if hosp not in history['hospital_metrics']:
                    history['hospital_metrics'][hosp] = {
                        'aucs': [],
                        'is_free_rider': m.get('free_rider', False)
                    }
                history['hospital_metrics'][hosp]['aucs'].append(m["auc"])
        
        print(f"\n{'='*60}")
        print(f"Round {len(history['rounds'])} Summary:")
        print(f"  Contributing clients: {len(contributors)}")
        print(f"  Free-riders: {len(free_riders)}")
        print(f"  Average AUC: {avg_auc:.4f}")
        print(f"{'='*60}")
        
        return {"auc": avg_auc, "contributors": len(contributors), "free_riders": len(free_riders)}
    
    return {}


def aggregate_fit_with_free_riders(
    server_round: int,
    results: List[Tuple[Parameters, int, Metrics]],
    failures: List[Tuple[int, Exception]],
) -> Tuple[Optional[Parameters], Dict]:
    """
    Aggregate model updates, ignoring free-riders (who have no updates).
    
    Standard FedAvg but filtering out clients with 0 examples.
    """
    if not results:
        return None, {}
    
    # Filter out free-riders (num_examples = 0)
    valid_results = [(params, num_examples, metrics) 
                     for params, num_examples, metrics in results 
                     if num_examples > 0]
    
    if not valid_results:
        print("⚠️  No valid updates from contributing clients!")
        return None, {}
    
    # Standard FedAvg on valid results only
    total_examples = sum(num_examples for _, num_examples, _ in valid_results)
    weighted_weights = []
    
    for params, num_examples, _ in valid_results:
        weight = num_examples / total_examples
        weighted_weights.append((params, weight))
    
    # Aggregate parameters (simplified - actual implementation would use Flower's utils)
    # This is handled by the strategy's base aggregate_fit
    return None, {"total_examples": total_examples, "contributors": len(valid_results)}


def save_results():
    """Save training history"""
    os.makedirs('results', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    with open(f'results/fl_history_{timestamp}.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\n💾 History saved to results/fl_history_{timestamp}.json")


def plot_final_results():
    """Plot comprehensive results including free-rider analysis"""
    if not history['rounds']:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Global AUC over rounds
    ax = axes[0, 0]
    ax.plot(history['rounds'], history['avg_auc'], 'b-o', linewidth=2, markersize=8)
    ax.set_xlabel('Round')
    ax.set_ylabel('Average AUC')
    ax.set_title('Global Model Performance')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.5, 1.0)
    
    # Plot 2: Client participation
    ax = axes[0, 1]
    width = 0.35
    x = np.arange(len(history['rounds']))
    ax.bar(x - width/2, history['contributing_clients'], width, label='Contributors', color='skyblue')
    ax.bar(x + width/2, history['free_riders'], width, label='Free-riders', color='lightcoral')
    ax.set_xlabel('Round')
    ax.set_ylabel('Number of Clients')
    ax.set_title('Client Participation')
    ax.set_xticks(x)
    ax.set_xticklabels(history['rounds'])
    ax.legend()
    
    # Plot 3: Hospital-specific performance
    ax = axes[1, 0]
    for hospital, data in history['hospital_metrics'].items():
        color = 'green' if not data['is_free_rider'] else 'red'
        linestyle = '-' if not data['is_free_rider'] else '--'
        label = f"{hospital} {'(FR)' if data['is_free_rider'] else ''}"
        ax.plot(range(1, len(data['aucs'])+1), data['aucs'], 
               label=label, color=color, linestyle=linestyle, marker='o')
    ax.set_xlabel('Round')
    ax.set_ylabel('AUC')
    ax.set_title('Performance by Hospital')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Free-rider vs Contributor comparison (text summary)
    ax = axes[1, 1]
    ax.axis('off')
    
    summary = "Final Results Summary:\n\n"
    contributors = [h for h, d in history['hospital_metrics'].items() if not d['is_free_rider']]
    free_riders = [h for h, d in history['hospital_metrics'].items() if d['is_free_rider']]
    
    summary += f"Contributing Hospitals ({len(contributors)}):\n"
    for h in contributors:
        aucs = history['hospital_metrics'][h]['aucs']
        summary += f"  {h}: {aucs[-1]:.4f} (final AUC)\n"
    
    summary += f"\nFree-Riding Hospitals ({len(free_riders)}):\n"
    for h in free_riders:
        aucs = history['hospital_metrics'][h]['aucs']
        summary += f"  {h}: {aucs[-1]:.4f} (final AUC)\n"
    
    summary += f"\nGlobal Average AUC: {history['avg_auc'][-1]:.4f}"
    
    ax.text(0.1, 0.5, summary, transform=ax.transAxes, fontsize=10,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig('results/federated_results.png', dpi=300, bbox_inches='tight')
    print("📊 Final plot saved to results/federated_results.png")
    plt.close()


if __name__ == "__main__":
    # Custom strategy that handles free-riders
    from flwr.server.strategy.fedavg import FedAvg
    
    class FedAvgWithFreeRiders(FedAvg):
        def aggregate_evaluate(
            self,
            server_round: int,
            results: List[Tuple[int, Metrics]],
            failures: List[Tuple[int, Exception]],
        ) -> Tuple[Optional[float], Dict]:
            """Override to use our custom aggregation"""
            return None, weighted_average_with_free_riders(results)
        
        def aggregate_fit(
            self,
            server_round: int,
            results: List[Tuple[Parameters, int, Metrics]],
            failures: List[Tuple[int, Exception]],
        ) -> Tuple[Optional[Parameters], Dict]:
            """Filter out free-riders (0 examples) from aggregation"""
            valid_results = [(p, n, m) for p, n, m in results if n > 0]
            if not valid_results:
                return None, {}
            # Call parent with filtered results
            return super().aggregate_fit(server_round, valid_results, failures)
    
    strategy = FedAvgWithFreeRiders(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=1,  # Allow training with just 1 contributor
        min_evaluate_clients=1,
        min_available_clients=1,
    )
    
    config = ServerConfig(num_rounds=10)
    
    print(f"\n{'='*60}")
    print("FEDERATED LEARNING SERVER (with Free-Rider Support)")
    print(f"{'='*60}")
    print("This server handles both contributing clients and free-riders.")
    print("Free-riders are identified by num_examples=0 in fit().")
    print(f"{'='*60}\n")
    
    try:
        start_server(
            server_address="0.0.0.0:8080",
            config=config,
            strategy=strategy,
        )
    finally:
        save_results()
        plot_final_results()