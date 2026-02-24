import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import SplineTransformer
from sklearn.metrics import (roc_auc_score, classification_report, 
                            confusion_matrix, accuracy_score)
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class PyTorchLogisticRegression(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        return torch.sigmoid(self.linear(x))

def preprocess_data(X_df):
    """Preprocess data with spline transformation for PSA"""
    age = X_df['age'].values.reshape(-1, 1)
    psa = X_df['PSA'].values.reshape(-1, 1)
    pv = X_df['PV'].values.reshape(-1, 1)
    pirads = X_df['PIRADS'].values.reshape(-1, 1)
    ari = X_df['5ARI'].values.reshape(-1, 1)
    
    spline = SplineTransformer(degree=3, n_knots=5)
    psa_spline = spline.fit_transform(psa)
    
    X_processed = np.hstack([
        age,
        psa_spline,
        pv,
        pirads,
        ari
    ])
    
    return X_processed

def train_local_model(hospital_data):
    """Train and evaluate a local model for a hospital"""
    X = hospital_data.drop('sig_cancer', axis=1)
    y = hospital_data['sig_cancer'].values.astype(int)
    
    psa = X['PSA'].values.reshape(-1, 1)
    spline = SplineTransformer(degree=3, n_knots=5)
    spline.fit(psa)
    
    X_processed = preprocess_data(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    
    # Create and train PyTorch model
    input_dim = X_train.shape[1]
    model = PyTorchLogisticRegression(input_dim)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    for epoch in range(500):
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()
    
    # Predictions
    model.eval()
    with torch.no_grad():
        y_prob = model(X_test_t).numpy().flatten()
        y_pred = (y_prob >= 0.5).astype(int)
    
    # Metrics
    auc = roc_auc_score(y_test, y_prob)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    return {
        'model': model,
        'preprocessor': spline,
        'auc': auc,
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm,
        'train_size': len(X_train),
        'test_size': len(X_test)
    }

def plot_confusion_matrix(cm, hospital_name, save_dir='plots'):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Non-Cancer', 'Cancer'],
                yticklabels=['Non-Cancer', 'Cancer'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {hospital_name}')
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(f"{save_dir}/{hospital_name}_confusion_matrix.png", 
                bbox_inches='tight', dpi=300)
    plt.close()

def get_country(hospital_name):
    """Extract country from hospital name"""
    country_map = {
        'Germany1': 'Germany', 'Germany2': 'Germany',
        'Turkey': 'Turkey', 'Spain': 'Spain', 'Italy': 'Italy',
        'USA1': 'USA', 'USA2': 'USA',
        'UK': 'UK', 'Finland': 'Finland',
        'China1': 'China', 'China2': 'China',
        'Netherlands': 'Netherlands', 'Korea': 'Korea'
    }
    return country_map.get(hospital_name, hospital_name)

def plot_country_heatmap(results, save_dir='plots'):
    """Generate heatmap for all countries showing performance metrics"""
    country_metrics = {}
    
    for hosp_name, result in results.items():
        if result is None:
            continue
        country = get_country(hosp_name)
        if country not in country_metrics:
            country_metrics[country] = {'auc': [], 'accuracy': []}
        country_metrics[country]['auc'].append(result['auc'])
        country_metrics[country]['accuracy'].append(result['accuracy'])
    
    agg_metrics = {}
    for country, metrics in country_metrics.items():
        agg_metrics[country] = {
            'AUC': np.mean(metrics['auc']),
            'Accuracy': np.mean(metrics['accuracy'])
        }
    
    heatmap_df = pd.DataFrame(agg_metrics).T
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(heatmap_df, annot=True, fmt='.3f', cmap='YlOrRd', 
                cbar_kws={'label': 'Score'}, linewidths=0.5)
    plt.xlabel('Metric')
    plt.ylabel('Country')
    plt.title('Local Model Performance by Country')
    plt.tight_layout()
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(f"{save_dir}/country_heatmap.png", bbox_inches='tight', dpi=300)
    plt.close()
    print(f"\n🌍 Country heatmap saved to: plots/country_heatmap.png")

def format_classification_report(report):
    """Format classification report for display"""
    # Convert report to DataFrame
    report_df = pd.DataFrame(report).iloc[:-1, :].T
    
    # Format values
    for col in report_df.columns:
        report_df[col] = report_df[col].apply(
            lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else str(x)
        )
    
    return report_df

def main():
    # Create directories
    os.makedirs('plots', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    # Load dataset
    with open('data/data.pkl', 'rb') as f:
        dataset = pickle.load(f)
    
    # Train models for each hospital
    results = {}
    for hosp_name, hosp_data in dataset.items():
        print(f"\n{'='*60}")
        print(f"Training model for {hosp_name}...")
        print('='*60)
        
        df = pd.DataFrame(hosp_data)
        
        # Skip if no class variation
        if df['sig_cancer'].nunique() == 1:
            print(f"⚠️  Skipping {hosp_name}: No class variation")
            results[hosp_name] = None
            continue
            
        # Train model
        results[hosp_name] = train_local_model(df)
        
        # Save model
        model_path = f"{hosp_name}_model.pth"
        torch.save({
            'model_state_dict': results[hosp_name]['model'].state_dict(),
            'input_dim': results[hosp_name]['model'].linear.in_features,
            'preprocessor': results[hosp_name]['preprocessor']
        }, model_path)
        print(f"💾 Model saved to: {model_path}")
        
        # Print metrics
        print(f"\n📊 Evaluation Metrics:")
        print(f"AUC: {results[hosp_name]['auc']:.4f}")
        print(f"Accuracy: {results[hosp_name]['accuracy']:.4f}")
        
        # Display classification report
        print("\n📋 Classification Report:")
        report_df = format_classification_report(results[hosp_name]['report'])
        print(tabulate(report_df, headers='keys', tablefmt='psql'))
        
        # Plot confusion matrix
        plot_confusion_matrix(
            results[hosp_name]['confusion_matrix'], 
            hosp_name
        )
        print(f"\n📈 Confusion matrix saved to: plots/{hosp_name}_confusion_matrix.png")
        
        # Save detailed report
        with open(f"reports/{hosp_name}_report.txt", 'w') as f:
            f.write(f"Hospital: {hosp_name}\n")
            f.write(f"AUC: {results[hosp_name]['auc']:.4f}\n")
            f.write(f"Accuracy: {results[hosp_name]['accuracy']:.4f}\n")
            f.write("\nClassification Report:\n")
            f.write(tabulate(report_df, headers='keys', tablefmt='psql'))
            f.write("\n\nConfusion Matrix:\n")
            f.write(str(results[hosp_name]['confusion_matrix']))
    
    # Generate summary table
    print("\n\n" + "="*70)
    print("LOCAL MODEL PERFORMANCE SUMMARY")
    print("="*70)
    print(f"{'Hospital':<12} | {'AUC':>8} | {'Acc':>6} | {'Train':>6} | {'Test':>6} | {'Class 0':>8} | {'Class 1':>8}")
    print("-"*70)
    
    for hosp_name, result in results.items():
        if result is None:
            print(f"{hosp_name:<12} | {'N/A':>8} | {'N/A':>6} | {'N/A':>6} | {'N/A':>6} | {'N/A':>8} | {'N/A':>8}")
            continue
            
        report = result['report']
        class_0 = report.get('0', {}).get('precision', 'N/A')
        class_1 = report.get('1', {}).get('precision', 'N/A')
        
        auc_str = f"{result['auc']:.4f}"
        acc_str = f"{result['accuracy']:.4f}"
        print(f"{hosp_name:<12} | {auc_str:>8} | {acc_str:>6} | "
              f"{result['train_size']:>6} | {result['test_size']:>6} | "
              f"{class_0:>8} | {class_1:>8}")

    plot_country_heatmap(results)

if __name__ == "__main__":
    main()
