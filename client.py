# client.py
import flwr as fl
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.metrics import roc_auc_score, accuracy_score
import pickle
import argparse
import warnings
warnings.filterwarnings('ignore')

# Define PyTorch Model
class ProstateCancerModel(nn.Module):
    def __init__(self, input_dim):
        super(ProstateCancerModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        return torch.sigmoid(self.linear(x))

# Load and preprocess data
def preprocess_data(X_df):
    """Preprocess data with spline transformation for PSA"""
    # Extract features
    age = X_df['age'].values.reshape(-1, 1)
    psa = X_df['PSA'].values.reshape(-1, 1)
    pv = X_df['PV'].values.reshape(-1, 1)
    pirads = X_df['PIRADS'].values.reshape(-1, 1)
    ari = X_df['5ARI'].values.reshape(-1, 1)
    
    # Apply spline transformation to PSA
    # degree=3, n_knots=5 creates (n_knots + degree - 1) = 5 + 3 - 1 = 7 features
    spline = SplineTransformer(degree=3, n_knots=5)
    psa_spline = spline.fit_transform(psa)
    
    # Combine features: 1 (age) + 7 (psa_spline) + 1 (pv) + 1 (pirads) + 1 (ari) = 11 features
    X_processed = np.hstack([
        age,
        psa_spline,
        pv,
        pirads,
        ari
    ])
    
    print(f"   Feature dimensions: age={age.shape[1]}, psa_spline={psa_spline.shape[1]}, " +
          f"pv={pv.shape[1]}, pirads={pirads.shape[1]}, ari={ari.shape[1]}")
    print(f"   Total features: {X_processed.shape[1]}")
    
    return X_processed

def load_client_data(hospital_id):
    """Load and preprocess hospital-specific data"""
    try:
        with open('data/data.pkl', 'rb') as f:
            dataset = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: data/data.pkl not found. Please ensure the data file exists.")
        return None, None, None
    
    if hospital_id not in dataset:
        print(f"Error: Hospital '{hospital_id}' not found in dataset.")
        print(f"Available hospitals: {list(dataset.keys())}")
        return None, None, None
    
    df = pd.DataFrame(dataset[hospital_id])
    
    # Check if data has required columns
    required_cols = ['age', 'PSA', 'PV', 'PIRADS', '5ARI', 'sig_cancer']
    if not all(col in df.columns for col in required_cols):
        print(f"Error: Missing required columns. Found: {df.columns.tolist()}")
        return None, None, None
    
    # Skip if no class variation
    if df['sig_cancer'].nunique() == 1:
        print(f"Warning: {hospital_id} has no class variation (all samples are class {df['sig_cancer'].iloc[0]})")
        return None, None, None
    
    print(f"   Data shape: {df.shape}")
    print(f"   Class distribution: {df['sig_cancer'].value_counts().to_dict()}")
    
    # Separate features and target
    X = df.drop('sig_cancer', axis=1)
    y = df['sig_cancer'].astype(int)
    
    # Preprocess data
    X_processed = preprocess_data(X)
    input_dim = X_processed.shape[1]  # Get actual input dimension
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_processed)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Convert to PyTorch tensors
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
    )
    
    test_dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)
    )
    
    return train_dataset, test_dataset, input_dim

# Flower Client
class FederatedClient(fl.client.NumPyClient):
    def __init__(self, hospital_id):
        self.hospital_id = hospital_id
        self.train_dataset, self.test_dataset, self.input_dim = load_client_data(hospital_id)
        
        if self.train_dataset is None:
            raise ValueError(f"Failed to load data for hospital {hospital_id}")
        
        # Create model with actual input dimension
        self.model = ProstateCancerModel(input_dim=self.input_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        print(f"✅ Client initialized for {hospital_id}")
        print(f"   - Device: {self.device}")
        print(f"   - Input dimension: {self.input_dim}")
        print(f"   - Training samples: {len(self.train_dataset)}")
        print(f"   - Test samples: {len(self.test_dataset)}")
        print(f"   - Model parameters: {sum(p.numel() for p in self.model.parameters())}")
    
    def get_parameters(self, config):
        """Return model parameters as NumPy arrays"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        """Load parameters from NumPy arrays"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
    
    def fit(self, parameters, config):
        """Train the model locally"""
        self.set_parameters(parameters)
        
        # Training configuration
        epochs = config.get("epochs", 5)
        lr = config.get("lr", 0.0001)
        batch_size = config.get("batch_size", 32)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCELoss()
        
        train_loader = torch.utils.data.DataLoader(
            self.train_dataset, batch_size=batch_size, shuffle=True
        )
        
        print(f"\n📚 Training {self.hospital_id} for {epochs} epochs...")
        
        # Training loop
        self.model.train()
        total_loss = 0
        for epoch in range(epochs):
            epoch_loss = 0
            batch_count = 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                # Verify dimensions
                if epoch == 0 and batch_count == 0:
                    print(f"   Input shape: {inputs.shape}, Label shape: {labels.shape}")
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                batch_count += 1
            
            avg_loss = epoch_loss / len(train_loader)
            total_loss += avg_loss
            print(f"   Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
        
        print(f"✅ Training completed for {self.hospital_id}")
        
        # Return updated parameters and training info
        return self.get_parameters(config={}), len(self.train_dataset), {
            "loss": total_loss / epochs,
            "hospital": self.hospital_id
        }
    
    def evaluate(self, parameters, config):
        """Evaluate the model on local test set"""
        self.set_parameters(parameters)
        criterion = nn.BCELoss()
        
        test_loader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=32, shuffle=False
        )
        
        self.model.eval()
        y_true = []
        y_pred = []
        total_loss = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(outputs.cpu().numpy())
        
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        
        # Calculate metrics
        auc = roc_auc_score(y_true, y_pred)
        accuracy = accuracy_score(y_true, (y_pred > 0.5).astype(int))
        avg_loss = total_loss / len(test_loader)
        
        print(f"📊 Evaluation for {self.hospital_id}: AUC={auc:.4f}, Accuracy={accuracy:.4f}")
        
        return avg_loss, len(self.test_dataset), {
            "auc": float(auc),
            "accuracy": float(accuracy),
            "hospital": self.hospital_id,
            "loss": avg_loss
        }

def main():
    parser = argparse.ArgumentParser(description='Federated Learning Client')
    parser.add_argument('--hospital', type=str, required=True, 
                       help='Hospital ID (e.g., Germany1, Spain, etc.)')
    parser.add_argument('--server', type=str, default='localhost:8080',
                       help='Server address (default: localhost:8080)')
    
    args = parser.parse_args()
    
    print(f"🏥 Starting Federated Learning Client for Hospital: {args.hospital}")
    print(f"🌐 Connecting to server at: {args.server}")
    
    try:
        # Create client
        client = FederatedClient(args.hospital)
        
        # Start Flower client with to_client() for newer versions
        try:
            # Try new API first
            fl.client.start_client(
                server_address=args.server,
                client=client.to_client()
            )
        except AttributeError:
            # Fall back to old API
            fl.client.start_numpy_client(
                server_address=args.server,
                client=client
            )
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())