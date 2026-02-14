# free_rider.py
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report, confusion_matrix
from tabulate import tabulate
import flwr as fl
import torch
import torch.nn as nn
import argparse
import warnings
import os
import json
from datetime import datetime
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class ProstateCancerModel(nn.Module):
    """Same architecture as client.py"""
    def __init__(self, input_dim):
        super(ProstateCancerModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        return torch.sigmoid(self.linear(x))


def preprocess_data(X_df):
    """Preprocess data with spline transformation for PSA - same as client.py"""
    age = X_df['age'].values.reshape(-1, 1)
    psa = X_df['PSA'].values.reshape(-1, 1)
    pv = X_df['PV'].values.reshape(-1, 1)
    pirads = X_df['PIRADS'].values.reshape(-1, 1)
    ari = X_df['5ARI'].values.reshape(-1, 1)
    
    spline = SplineTransformer(degree=3, n_knots=5)
    psa_spline = spline.fit_transform(psa)
    
    X_processed = np.hstack([age, psa_spline, pv, pirads, ari])
    return X_processed


def load_and_preprocess_data(hospital_id):
    """Load and preprocess hospital data without participating in training"""
    with open('data/data.pkl', 'rb') as f:
        dataset = pickle.load(f)
    
    if hospital_id not in dataset:
        raise ValueError(f"Hospital '{hospital_id}' not found. Available: {list(dataset.keys())}")
    
    df = pd.DataFrame(dataset[hospital_id])
    
    if df['sig_cancer'].nunique() == 1:
        print(f"⚠️  Warning: {hospital_id} has no class variation")
    
    print(f"📊 Free-rider data: {df.shape[0]} samples")
    print(f"   Class distribution: {df['sig_cancer'].value_counts().to_dict()}")
    
    X = df.drop('sig_cancer', axis=1)
    y = df['sig_cancer'].astype(int)
    
    X_processed = preprocess_data(X)
    input_dim = X_processed.shape[1]
    
    # Normalize (fit on own data as free-rider would do)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_processed)
    
    # Split for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return (X_train, y_train.values, X_test, y_test.values, input_dim, scaler)


class FreeRiderClient(fl.client.NumPyClient):
    """
    Free-rider client that receives global model updates but doesn't contribute
    training data. According to the paper, this strategy is viable for small
    hospitals where FL training provides minimal benefit over using the 
    federated model directly.
    """
    
    def __init__(self, hospital_id, server_address):
        self.hospital_id = hospital_id
        self.server_address = server_address
        self.round_received = 0
        
        # Load local data for evaluation only
        self.X_train, self.y_train, self.X_test, self.y_test, self.input_dim, self.scaler = \
            load_and_preprocess_data(hospital_id)
        
        # Initialize model (will receive parameters from server)
        self.model = ProstateCancerModel(input_dim=self.input_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Metrics tracking
        self.metrics_history = []
        
        print(f"\n🏥 Free-Rider Client: {hospital_id}")
        print(f"   Device: {self.device}")
        print(f"   Input dimension: {self.input_dim}")
        print(f"   Test samples: {len(self.X_test)}")
        print(f"   ⚠️  NOT contributing to training (free-riding mode)")
    
    def get_parameters(self, config):
        """
        Return current model parameters.
        Free-riders return their current parameters but don't train.
        """
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        """Load parameters from server (global model)"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
        self.round_received += 1
    
    def fit(self, parameters, config):
        """
        FREE-RIDER BEHAVIOR: Do not train on local data.
        
        According to the paper (Section 5):
        "smaller hospitals might prefer the free-rider approach due to 
        minimal AUC loss compared to federated training"
        
        We simply:
        1. Receive global parameters
        2. Return them unchanged (no local training)
        3. Report minimal metadata
        """
        self.set_parameters(parameters)
        
        print(f"\n🔄 Round {self.round_received} | Free-rider: {self.hospital_id}")
        print(f"   ⏭️  Skipping local training (free-riding)")
        
        # Return unchanged parameters and 0 training examples
        # This is the key difference: num_examples = 0
        return self.get_parameters(config={}), 0, {
            "hospital": self.hospital_id,
            "free_rider": True,
            "train_samples": 0,
            "message": "free_riding_no_training"
        }
    
    def evaluate(self, parameters, config):
        """
        Evaluate the global model on local test data.
        This measures how well the federated model generalizes to this hospital.
        """
        self.set_parameters(parameters)
        
        self.model.eval()
        X_test_tensor = torch.tensor(self.X_test, dtype=torch.float32).to(self.device)
        y_test_tensor = torch.tensor(self.y_test, dtype=torch.float32).unsqueeze(1).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_test_tensor)
            y_pred_prob = outputs.cpu().numpy().flatten()
            y_pred = (y_pred_prob > 0.5).astype(int)
        
        # Calculate metrics
        auc = roc_auc_score(self.y_test, y_pred_prob)
        accuracy = accuracy_score(self.y_test, y_pred)
        
        # Store metrics
        metrics = {
            'round': self.round_received,
            'auc': auc,
            'accuracy': accuracy,
            'timestamp': datetime.now().isoformat()
        }
        self.metrics_history.append(metrics)
        
        print(f"   📊 Evaluation: AUC={auc:.4f}, Accuracy={accuracy:.4f}")
        
        # Return evaluation results
        # Note: num_examples is non-zero for evaluation (we do evaluate)
        return 0.0, len(self.X_test), {
            "auc": float(auc),
            "accuracy": float(accuracy),
            "hospital": self.hospital_id,
            "free_rider": True,
            "eval_samples": len(self.X_test)
        }
    
    def save_results(self, output_dir='free_rider_results'):
        """Save evaluation results and comparison with local training"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save metrics history
        results = {
            'hospital': self.hospital_id,
            'mode': 'free_rider',
            'metrics_history': self.metrics_history,
            'final_auc': self.metrics_history[-1]['auc'] if self.metrics_history else None,
            'test_samples': len(self.X_test)
        }
        
        with open(f"{output_dir}/{self.hospital_id}_free_rider.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        # Plot performance over rounds
        if len(self.metrics_history) > 1:
            self.plot_performance(output_dir)
        
        print(f"\n💾 Results saved to {output_dir}/{self.hospital_id}_free_rider.json")
        return results
    
    def plot_performance(self, output_dir):
        """Plot how free-rider performance evolves with global model"""
        rounds = [m['round'] for m in self.metrics_history]
        aucs = [m['auc'] for m in self.metrics_history]
        
        plt.figure(figsize=(10, 6))
        plt.plot(rounds, aucs, 'g-', marker='o', linewidth=2, markersize=8, label='Free-Rider AUC')
        plt.xlabel('Federated Round (Model Updates Received)', fontsize=12)
        plt.ylabel('AUC', fontsize=12)
        plt.title(f'Free-Rider Performance: {self.hospital_id}\n(Using Global Model Without Training)', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.ylim(0.5, 1.0)
        
        plt.savefig(f"{output_dir}/{self.hospital_id}_performance.png", dpi=300, bbox_inches='tight')
        plt.close()


def run_free_rider(hospital_id, server_address="localhost:8080"):
    """Run a free-rider client"""
    print(f"\n{'='*60}")
    print(f"🚀 Starting FREE-RIDER Client for {hospital_id}")
    print(f"{'='*60}")
    
    try:
        client = FreeRiderClient(hospital_id, server_address)
        
        # Start Flower client
        try:
            fl.client.start_client(
                server_address=server_address,
                client=client.to_client()
            )
        except AttributeError:
            fl.client.start_numpy_client(
                server_address=server_address,
                client=client
            )
        
        # Save results after completion
        client.save_results()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


def compare_strategies(hospital_id):
    """
    Compare three strategies for a hospital as described in the paper:
    1. Local training only
    2. Federated learning (contributing)
    3. Free-riding (using global model)
    
    This helps determine which strategy is optimal based on data size.
    """
    print(f"\n{'='*70}")
    print(f"📊 STRATEGY COMPARISON for {hospital_id}")
    print(f"{'='*70}")
    
    # Load data
    with open('data/data.pkl', 'rb') as f:
        dataset = pickle.load(f)
    
    df = pd.DataFrame(dataset[hospital_id])
    n_samples = len(df)
    
    print(f"\nHospital: {hospital_id}")
    print(f"Total samples: {n_samples}")
    print(f"Class distribution: {df['sig_cancer'].value_counts().to_dict()}")
    
    # According to paper findings:
    print(f"\n📋 Recommendation based on paper findings:")
    if n_samples < 100:
        print(f"   → Small dataset (<100): FREE-RIDING recommended")
        print(f"     'Hospitals with very small datasets see negligible")
        print(f"      improvements from FL compared to free-riding'")
    elif n_samples < 250:
        print(f"   → Moderate dataset (100-250): FEDERATED LEARNING may help")
        print(f"     'Institutions with moderate datasets may achieve")
        print(f"      some gains through FL training'")
    else:
        print(f"   → Large dataset (>250): LOCAL TRAINING may be sufficient")
        print(f"     'Hospitals with extensive datasets often experience")
        print(f"      little to no advantage from FL'")
    
    return n_samples


def main():
    parser = argparse.ArgumentParser(description='Free-Rider Client for Federated Learning')
    parser.add_argument('--hospital', type=str, required=True,
                       help='Hospital ID to run as free-rider')
    parser.add_argument('--server', type=str, default='localhost:8080',
                       help='Server address (default: localhost:8080)')
    parser.add_argument('--compare', action='store_true',
                       help='Show strategy comparison before starting')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_strategies(args.hospital)
        input("\nPress Enter to continue with free-riding...")
    
    return run_free_rider(args.hospital, args.server)


if __name__ == "__main__":
    exit(main())