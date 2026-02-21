import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, classification_report, 
                            confusion_matrix, accuracy_score)
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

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

def train_random_forest_model(hospital_data):
    """Train and evaluate a Random Forest model for a hospital"""
    X = hospital_data.drop('sig_cancer', axis=1)
    y = hospital_data['sig_cancer'].values.astype(int)
    
    X_processed = preprocess_data(X)
    
    # Feature scaling for consistency
    scaler = StandardScaler()
    X_processed = scaler.fit_transform(X_processed)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Random Forest with tuned hyperparameters
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced',  # Handle class imbalance
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_processed, y, cv=5, scoring='roc_auc')
    
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    auc = roc_auc_score(y_test, y_prob)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    return {
        'model': model,
        'auc': auc,
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'cv_auc_mean': cv_scores.mean(),
        'cv_auc_std': cv_scores.std(),
        'feature_importance': model.feature_importances_
    }

def train_logistic_regression_model(hospital_data):
    """Train and evaluate a Logistic Regression model for comparison"""
    X = hospital_data.drop('sig_cancer', axis=1)
    y = hospital_data['sig_cancer'].values.astype(int)
    
    X_processed = preprocess_data(X)
    
    # Feature scaling
    scaler = StandardScaler()
    X_processed = scaler.fit_transform(X_processed)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Logistic Regression with class balancing
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_processed, y, cv=5, scoring='roc_auc')
    
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    auc = roc_auc_score(y_test, y_prob)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    return {
        'model': model,
        'auc': auc,
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'cv_auc_mean': cv_scores.mean(),
        'cv_auc_std': cv_scores.std()
    }

def plot_model_comparison(rf_results, lr_results, save_dir='comparison_plots'):
    """Plot comparison between Random Forest and Logistic Regression"""
    hospitals = []
    rf_aucs = []
    lr_aucs = []
    rf_accs = []
    lr_accs = []
    rf_cv_aucs = []
    lr_cv_aucs = []
    
    for hosp_name in rf_results.keys():
        if rf_results[hosp_name] is not None and lr_results[hosp_name] is not None:
            hospitals.append(hosp_name)
            rf_aucs.append(rf_results[hosp_name]['auc'])
            lr_aucs.append(lr_results[hosp_name]['auc'])
            rf_accs.append(rf_results[hosp_name]['accuracy'])
            lr_accs.append(lr_results[hosp_name]['accuracy'])
            rf_cv_aucs.append(rf_results[hosp_name]['cv_auc_mean'])
            lr_cv_aucs.append(lr_results[hosp_name]['cv_auc_mean'])
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # AUC Comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Test AUC
    x = np.arange(len(hospitals))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, rf_aucs, width, label='Random Forest', color='#2ecc71')
    axes[0, 0].bar(x + width/2, lr_aucs, width, label='Logistic Regression', color='#3498db')
    axes[0, 0].set_xlabel('Hospital')
    axes[0, 0].set_ylabel('AUC Score')
    axes[0, 0].set_title('Test AUC: Random Forest vs Logistic Regression')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(hospitals, rotation=45, ha='right')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy Comparison
    axes[0, 1].bar(x - width/2, rf_accs, width, label='Random Forest', color='#2ecc71')
    axes[0, 1].bar(x + width/2, lr_accs, width, label='Logistic Regression', color='#3498db')
    axes[0, 1].set_xlabel('Hospital')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Test Accuracy: Random Forest vs Logistic Regression')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(hospitals, rotation=45, ha='right')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # CV AUC Comparison
    axes[1, 0].bar(x - width/2, rf_cv_aucs, width, label='Random Forest', color='#2ecc71')
    axes[1, 0].bar(x + width/2, lr_cv_aucs, width, label='Logistic Regression', color='#3498db')
    axes[1, 0].set_xlabel('Hospital')
    axes[1, 0].set_ylabel('CV AUC Score')
    axes[1, 0].set_title('Cross-Validation AUC: Random Forest vs Logistic Regression')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(hospitals, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Scatter plot: RF vs LR AUC
    axes[1, 1].scatter(lr_aucs, rf_aucs, s=100, alpha=0.7, color='#e74c3c')
    axes[1, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Equal Performance')
    axes[1, 1].set_xlabel('Logistic Regression AUC')
    axes[1, 1].set_ylabel('Random Forest AUC')
    axes[1, 1].set_title('Random Forest vs Logistic Regression AUC')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    for i, hosp in enumerate(hospitals):
        axes[1, 1].annotate(hosp, (lr_aucs[i], rf_aucs[i]), 
                           xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/model_comparison.png", bbox_inches='tight', dpi=300)
    plt.close()
    print(f"\n📊 Model comparison plot saved to: {save_dir}/model_comparison.png")

def plot_feature_importance(results, save_dir='comparison_plots'):
    """Plot feature importance for Random Forest"""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    hosp_list = [(hosp, res) for hosp, res in results.items() if res is not None]
    
    for idx, (hosp_name, result) in enumerate(hosp_list[:12]):  # Max 12 plots
        importance = result['feature_importance']
        n_features = len(importance)
        
        # Build feature names dynamically to match the actual number of features
        # Age (1) + PSA spline (n_knots + degree - 1 = 7 for n_knots=5, degree=3) + PV (1) + PIRADS (1) + 5ARI (1) = 11 total
        feature_names = ['Age']
        feature_names += [f'PSA_Spline_{i}' for i in range(n_features - 4)]  # All PSA spline features
        feature_names += ['PV', 'PIRADS', '5ARI']
        
        # Ensure we match exactly
        feature_names = feature_names[:n_features]
        
        # Sort by importance
        sorted_idx = np.argsort(importance)
        sorted_importance = importance[sorted_idx]
        sorted_names = [feature_names[i] for i in sorted_idx]
        
        axes[idx].barh(sorted_names, sorted_importance, color='#9b59b6')
        axes[idx].set_xlabel('Importance')
        axes[idx].set_title(f'{hosp_name}')
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle('Random Forest Feature Importance by Hospital', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/feature_importance.png", bbox_inches='tight', dpi=300)
    plt.close()
    print(f"📊 Feature importance plot saved to: {save_dir}/feature_importance.png")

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

def format_classification_report(report):
    """Format classification report for display"""
    report_df = pd.DataFrame(report).iloc[:-1, :].T
    
    for col in report_df.columns:
        report_df[col] = report_df[col].apply(
            lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else str(x)
        )
    
    return report_df

def main():
    # Create directories
    os.makedirs('comparison_plots', exist_ok=True)
    os.makedirs('comparison_reports', exist_ok=True)
    
    # Load dataset
    with open('data/data.pkl', 'rb') as f:
        dataset = pickle.load(f)
    
    rf_results = {}
    lr_results = {}
    
    print("\n" + "="*70)
    print("TRAINING AND COMPARING MODELS")
    print("="*70)
    
    for hosp_name, hosp_data in dataset.items():
        print(f"\n{'='*60}")
        print(f"Processing {hosp_name}...")
        print('='*60)
        
        df = pd.DataFrame(hosp_data)
        
        # Skip if no class variation
        if df['sig_cancer'].nunique() == 1:
            print(f"⚠️  Skipping {hosp_name}: No class variation")
            rf_results[hosp_name] = None
            lr_results[hosp_name] = None
            continue
        
        # Train Random Forest
        print("\n🌲 Training Random Forest...")
        rf_results[hosp_name] = train_random_forest_model(df)
        
        # Train Logistic Regression
        print("📈 Training Logistic Regression...")
        lr_results[hosp_name] = train_logistic_regression_model(df)
        
        # Print comparison
        print(f"\n📊 {hosp_name} Results:")
        print("-" * 50)
        print(f"{'Metric':<25} | {'Random Forest':<15} | {'Logistic Reg':<15}")
        print("-" * 50)
        print(f"{'Test AUC':<25} | {rf_results[hosp_name]['auc']:<15.4f} | {lr_results[hosp_name]['auc']:<15.4f}")
        print(f"{'Test Accuracy':<25} | {rf_results[hosp_name]['accuracy']:<15.4f} | {lr_results[hosp_name]['accuracy']:<15.4f}")
        print(f"{'CV AUC (5-fold)':<25} | {rf_results[hosp_name]['cv_auc_mean']:<15.4f} | {lr_results[hosp_name]['cv_auc_mean']:<15.4f}")
        print(f"{'CV AUC Std':<25} | {rf_results[hosp_name]['cv_auc_std']:<15.4f} | {lr_results[hosp_name]['cv_auc_std']:<15.4f}")
        
        # Save detailed comparison report
        with open(f"comparison_reports/{hosp_name}_comparison.txt", 'w') as f:
            f.write(f"Hospital: {hosp_name}\n")
            f.write("="*50 + "\n\n")
            
            f.write("RANDOM FOREST RESULTS:\n")
            f.write(f"Test AUC: {rf_results[hosp_name]['auc']:.4f}\n")
            f.write(f"Test Accuracy: {rf_results[hosp_name]['accuracy']:.4f}\n")
            f.write(f"CV AUC (5-fold): {rf_results[hosp_name]['cv_auc_mean']:.4f} (+/- {rf_results[hosp_name]['cv_auc_std']*2:.4f})\n")
            f.write("\nClassification Report:\n")
            f.write(tabulate(format_classification_report(rf_results[hosp_name]['report']), headers='keys', tablefmt='psql'))
            
            f.write("\n\n" + "="*50 + "\n\n")
            
            f.write("LOGISTIC REGRESSION RESULTS:\n")
            f.write(f"Test AUC: {lr_results[hosp_name]['auc']:.4f}\n")
            f.write(f"Test Accuracy: {lr_results[hosp_name]['accuracy']:.4f}\n")
            f.write(f"CV AUC (5-fold): {lr_results[hosp_name]['cv_auc_mean']:.4f} (+/- {lr_results[hosp_name]['cv_auc_std']*2:.4f})\n")
            f.write("\nClassification Report:\n")
            f.write(tabulate(format_classification_report(lr_results[hosp_name]['report']), headers='keys', tablefmt='psql'))
            
            f.write("\n\n" + "="*50 + "\n")
            f.write("WINNER: ")
            if rf_results[hosp_name]['auc'] > lr_results[hosp_name]['auc']:
                f.write("Random Forest (higher test AUC)\n")
            elif lr_results[hosp_name]['auc'] > rf_results[hosp_name]['auc']:
                f.write("Logistic Regression (higher test AUC)\n")
            else:
                f.write("Tie\n")
    
    # Generate comprehensive summary
    print("\n\n" + "="*80)
    print("COMPREHENSIVE MODEL COMPARISON SUMMARY")
    print("="*80)
    print(f"{'Hospital':<12} | {'RF AUC':>8} | {'LR AUC':>8} | {'RF Acc':>7} | {'LR Acc':>7} | {'Winner':<15}")
    print("-"*80)
    
    rf_win_count = 0
    lr_win_count = 0
    tie_count = 0
    
    for hosp_name in rf_results.keys():
        if rf_results[hosp_name] is None:
            print(f"{hosp_name:<12} | {'N/A':>8} | {'N/A':>8} | {'N/A':>7} | {'N/A':>7} | {'Skipped':<15}")
            continue
        
        rf_auc = rf_results[hosp_name]['auc']
        lr_auc = lr_results[hosp_name]['auc']
        rf_acc = rf_results[hosp_name]['accuracy']
        lr_acc = lr_results[hosp_name]['accuracy']
        
        if rf_auc > lr_auc:
            winner = "Random Forest"
            rf_win_count += 1
        elif lr_auc > rf_auc:
            winner = "Logistic Reg"
            lr_win_count += 1
        else:
            winner = "Tie"
            tie_count += 1
        
        print(f"{hosp_name:<12} | {rf_auc:>8.4f} | {lr_auc:>8.4f} | {rf_acc:>7.4f} | {lr_acc:>7.4f} | {winner:<15}")
    
    print("="*80)
    print(f"\n🏆 OVERALL SUMMARY:")
    print(f"   Random Forest wins: {rf_win_count} hospitals")
    print(f"   Logistic Regression wins: {lr_win_count} hospitals")
    print(f"   Ties: {tie_count} hospitals")
    
    # Calculate averages
    valid_results = [(rf_results[h], lr_results[h]) for h in rf_results.keys() 
                     if rf_results[h] is not None]
    if valid_results:
        avg_rf_auc = np.mean([rf['auc'] for rf, _ in valid_results])
        avg_lr_auc = np.mean([lr['auc'] for _, lr in valid_results])
        avg_rf_acc = np.mean([rf['accuracy'] for rf, _ in valid_results])
        avg_lr_acc = np.mean([lr['accuracy'] for _, lr in valid_results])
        
        print(f"\n📊 AVERAGE PERFORMANCE:")
        print(f"   Random Forest - AUC: {avg_rf_auc:.4f}, Accuracy: {avg_rf_acc:.4f}")
        print(f"   Logistic Regression - AUC: {avg_lr_auc:.4f}, Accuracy: {avg_lr_acc:.4f}")
        
        if avg_rf_auc > avg_lr_auc:
            print(f"\n🎯 OVERALL WINNER: Random Forest (AUC improvement: {avg_rf_auc - avg_lr_auc:.4f})")
        elif avg_lr_auc > avg_rf_auc:
            print(f"\n🎯 OVERALL WINNER: Logistic Regression (AUC improvement: {avg_lr_auc - avg_rf_auc:.4f})")
        else:
            print(f"\n🎯 OVERALL: Tie (both models perform equally)")
    
    # Generate plots
    plot_model_comparison(rf_results, lr_results)
    plot_feature_importance(rf_results)
    
    print("\n✅ Comparison complete! Results saved to 'comparison_reports/' and 'comparison_plots/'")

if __name__ == "__main__":
    main()
