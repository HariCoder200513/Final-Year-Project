# compare_strategies.py (FIXED VERSION)
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')


def preprocess_data(X_df, spline=None, scaler=None, fit=True):
    """Preprocess with optional fitted transformers"""
    age = X_df['age'].values.reshape(-1, 1)
    psa = X_df['PSA'].values.reshape(-1, 1)
    pv = X_df['PV'].values.reshape(-1, 1)
    pirads = X_df['PIRADS'].values.reshape(-1, 1)
    ari = X_df['5ARI'].values.reshape(-1, 1)
    
    if fit:
        spline = SplineTransformer(degree=3, n_knots=5)
        psa_spline = spline.fit_transform(psa)
    else:
        psa_spline = spline.transform(psa)
    
    X_processed = np.hstack([age, psa_spline, pv, pirads, ari])
    
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_processed)
        return X_scaled, spline, scaler
    else:
        X_scaled = scaler.transform(X_processed)
        return X_scaled


def train_local_baseline(hospital_id, data_dict):
    """Train purely local model (no federation)"""
    print(f"\n{'='*50}")
    print(f"🏥 LOCAL TRAINING: {hospital_id}")
    print(f"{'='*50}")
    
    df = pd.DataFrame(data_dict[hospital_id])
    if df['sig_cancer'].nunique() <= 1:
        print(f"⚠️  Skipping {hospital_id}: no class variation")
        return None
    
    X = df.drop('sig_cancer', axis=1)
    y = df['sig_cancer'].astype(int)
    
    X_processed, spline, scaler = preprocess_data(X, fit=True)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Samples: {len(df)} (Train: {len(X_train)}, Test: {len(X_test)})")
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"✅ Local Model - AUC: {auc:.4f}, Accuracy: {acc:.4f}")
    
    return {
        'strategy': 'local',
        'hospital': hospital_id,
        'n_samples': len(df),
        'auc': auc,
        'accuracy': acc
    }


def simulate_free_rider_baseline(hospital_id, data_dict):
    """
    Simulate free-riding by training on other hospitals' data only.
    """
    print(f"\n{'='*50}")
    print(f"🌐 SIMULATED FREE-RIDING: {hospital_id}")
    print(f"{'='*50}")
    
    target_df = pd.DataFrame(data_dict[hospital_id])
    if target_df['sig_cancer'].nunique() <= 1:
        print(f"⚠️  Skipping {hospital_id}: no class variation")
        return None
    
    other_hospitals = [h for h in data_dict.keys() if h != hospital_id]
    
    train_dfs = []
    valid_others = 0
    for h in other_hospitals:
        df = pd.DataFrame(data_dict[h])
        if df['sig_cancer'].nunique() > 1:
            train_dfs.append(df)
            valid_others += 1
    
    if len(train_dfs) == 0:
        print("❌ No other hospitals with valid data")
        return None
    
    train_df = pd.concat(train_dfs, ignore_index=True)
    print(f"Training on {len(train_df)} samples from {valid_others} other hospitals")
    print(f"Testing on {len(target_df)} samples from {hospital_id}")
    
    # Preprocess training data (other hospitals)
    X_train_df = train_df.drop('sig_cancer', axis=1)
    y_train = train_df['sig_cancer'].astype(int)
    X_train_processed, spline, scaler = preprocess_data(X_train_df, fit=True)
    
    # Preprocess test data (target hospital) using same transformers
    X_test_df = target_df.drop('sig_cancer', axis=1)
    y_test = target_df['sig_cancer'].astype(int)
    X_test_processed = preprocess_data(X_test_df, spline=spline, scaler=scaler, fit=False)
    
    # Train model on other hospitals (simulating global model)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_processed, y_train)
    
    # Evaluate on target hospital
    y_prob = model.predict_proba(X_test_processed)[:, 1]
    y_pred = model.predict(X_test_processed)
    
    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"✅ Free-Rider Model - AUC: {auc:.4f}, Accuracy: {acc:.4f}")
    print(f"   (Trained on others, tested on {hospital_id})")
    
    return {
        'strategy': 'free_rider',
        'hospital': hospital_id,
        'n_samples': len(target_df),
        'auc': auc,
        'accuracy': acc
    }


def plot_comparison(results_df, output_dir='comparison_results'):
    """Create comparison plots as in the paper (Figure 5 style)"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Sort by sample size
    results_df = results_df.sort_values('n_samples')
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: AUC vs Sample Size by Strategy
    ax = axes[0, 0]
    for strategy in ['local', 'free_rider']:
        data = results_df[results_df['strategy'] == strategy]
        marker = 'o' if strategy == 'local' else '^'
        label = 'Local Training' if strategy == 'local' else 'Free-Riding'
        color = 'red' if strategy == 'local' else 'green'
        ax.scatter(data['n_samples'], data['auc'], marker=marker, s=100, 
                  label=label, alpha=0.7, color=color)
    
    ax.set_xlabel('Number of Samples')
    ax.set_ylabel('AUC')
    ax.set_title('AUC vs Dataset Size')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.5, 1.0)
    
    # Plot 2: Performance difference (Free-Rider - Local)
    ax = axes[0, 1]
    hospitals = results_df['hospital'].unique()
    diffs = []
    samples = []
    hosp_names = []
    
    for hosp in hospitals:
        local_row = results_df[(results_df['hospital'] == hosp) & 
                              (results_df['strategy'] == 'local')]
        fr_row = results_df[(results_df['hospital'] == hosp) & 
                           (results_df['strategy'] == 'free_rider')]
        
        if len(local_row) > 0 and len(fr_row) > 0:
            diff = fr_row['auc'].iloc[0] - local_row['auc'].iloc[0]
            diffs.append(diff)
            samples.append(local_row['n_samples'].iloc[0])
            hosp_names.append(hosp)
    
    colors = ['green' if d > 0 else 'red' for d in diffs]
    y_pos = range(len(diffs))
    ax.barh(y_pos, diffs, color=colors, alpha=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{h}\n({s})" for h, s in zip(hosp_names, samples)], fontsize=8)
    ax.set_xlabel('AUC Difference (Free-Rider - Local)')
    ax.set_title('Free-Rider vs Local Performance Gap')
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Plot 3: Strategy recommendation by size category  # FIXED VERSION
    ax = axes[1, 0]
    
    # Create size categories
    def categorize_size(n):
        if n < 100:
            return '<100\n(Free-ride)'
        elif n < 250:
            return '100-250\n(FL may help)'
        elif n < 500:
            return '250-500\n(Local ok)'
        else:
            return '>500\n(Local best)'
    
    results_df['size_category'] = results_df['n_samples'].apply(categorize_size)
    
    # Calculate average AUC per strategy per category
    pivot = results_df.pivot_table(values='auc', index='size_category', 
                                   columns='strategy', aggfunc='mean')
    
    # Reorder index logically
    category_order = ['<100\n(Free-ride)', '100-250\n(FL may help)', 
                     '250-500\n(Local ok)', '>500\n(Local best)']
    pivot = pivot.reindex([c for c in category_order if c in pivot.index])
    
    pivot.plot(kind='bar', ax=ax, color=['lightcoral', 'skyblue'])
    ax.set_ylabel('Average AUC')
    ax.set_title('Average Performance by Dataset Size')
    ax.legend(['Free-Rider', 'Local'])
    ax.set_ylim(0.5, 1.0)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Plot 4: Summary table as text
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = "Strategy Recommendations (from paper):\\n\\n"
    summary_text += "• < 100 samples: FREE-RIDING\\n"
    summary_text += "  Minimal benefit from FL training\\n\\n"
    summary_text += "• 100-250 samples: FEDERATED LEARNING\\n"
    summary_text += "  Moderate gains possible\\n\\n"
    summary_text += "• > 250 samples: LOCAL TRAINING\\n"
    summary_text += "  Sufficient data, avoid FL complexity\\n\\n"
    summary_text += "Key Insight:\\n"
    summary_text += "Free-riding is viable when AUC loss is minimal\\n"
    summary_text += "compared to active FL participation."
    
    ax.text(0.1, 0.5, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/strategy_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\\n📊 Comparison plot saved to {output_dir}/strategy_comparison.png")
    plt.close()
    
    # Save results table
    results_df.to_csv(f'{output_dir}/comparison_results.csv', index=False)
    print(f"📄 Results table saved to {output_dir}/comparison_results.csv")


def print_recommendations(results_df):
    """Print hospital-specific recommendations"""
    print(f"\\n{'='*70}")
    print("HOSPITAL-SPECIFIC RECOMMENDATIONS")
    print(f"{'='*70}")
    
    hospitals = results_df['hospital'].unique()
    
    for hospital in sorted(hospitals):
        hosp_data = results_df[results_df['hospital'] == hospital]
        if len(hosp_data) < 2:
            continue
            
        local_row = hosp_data[hosp_data['strategy'] == 'local']
        fr_row = hosp_data[hosp_data['strategy'] == 'free_rider']
        
        if len(local_row) == 0 or len(fr_row) == 0:
            continue
            
        local_auc = local_row['auc'].iloc[0]
        fr_auc = fr_row['auc'].iloc[0]
        n_samples = local_row['n_samples'].iloc[0]
        
        diff = fr_auc - local_auc  # Positive means free-rider is better
        
        # Recommendation logic based on paper
        if n_samples < 100:
            if diff > -0.05:  # Less than 5% loss
                recommendation = "FREE-RIDE (small data, minimal loss)"
            else:
                recommendation = "CONTRIBUTE (despite small size, large gap)"
        elif n_samples < 250:
            if diff > 0:
                recommendation = "FREE-RIDE (surprisingly better)"
            elif diff > -0.03:
                recommendation = "FREE-RIDE or FL (minimal difference)"
            else:
                recommendation = "FEDERATED LEARNING (FL helps)"
        else:
            if local_auc > fr_auc + 0.02:
                recommendation = "LOCAL TRAINING (sufficient data)"
            else:
                recommendation = "FREE-RIDE (global model generalizes well)"
        
        print(f"\\n{hospital} (n={n_samples}):")
        print(f"  Local AUC:      {local_auc:.4f}")
        print(f"  Free-Rider AUC: {fr_auc:.4f}")
        print(f"  Difference:     {diff:+.4f}")
        print(f"  → {recommendation}")


def main():
    print(f"\\n{'='*70}")
    print("COMPARING LOCAL TRAINING vs FREE-RIDING STRATEGIES")
    print("Based on: 'Towards practical federated learning and evaluation")
    print("          for medical prediction models'")
    print(f"{'='*70}")
    
    # Load data
    with open('data/data.pkl', 'rb') as f:
        data_dict = pickle.load(f)
    
    hospitals = list(data_dict.keys())
    print(f"\\nFound {len(hospitals)} hospitals: {hospitals}")
    
    all_results = []
    
    for hospital in hospitals:
        # Local training
        local_result = train_local_baseline(hospital, data_dict)
        if local_result:
            all_results.append(local_result)
        
        # Free-rider simulation
        fr_result = simulate_free_rider_baseline(hospital, data_dict)
        if fr_result:
            all_results.append(fr_result)
    
    # Create comparison DataFrame
    results_df = pd.DataFrame(all_results)
    
    if len(results_df) > 0:
        print(f"\\n{'='*70}")
        print("RESULTS SUMMARY")
        print(f"{'='*70}")
        print(results_df.to_string())
        
        # Create visualizations
        plot_comparison(results_df)
        
        # Print detailed recommendations
        print_recommendations(results_df)
    
    print(f"\\n{'='*70}")
    print("To run actual federated learning with free-riders:")
    print("  1. Start server: python fl_server_with_free_riders.py")
    print("  2. Start contributing clients: python client.py --hospital <name>")
    print("  3. Start free-rider: python free_rider.py --hospital <name>")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()