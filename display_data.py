import pickle
import pandas as pd
import numpy as np

def display_full_dataset(file_path):
    """Display the full dataset in a readable format"""
    try:
        # Load dataset
        with open(file_path, 'rb') as f:
            dataset = pickle.load(f)
        
        print(f"=== Dataset Overview ===")
        print(f"Number of hospitals: {len(dataset)}")
        print(f"Hospital names: {list(dataset.keys())}")
        
        # Display data for each hospital
        for hosp_name, hosp_data in dataset.items():
            print(f"\n=== {hosp_name} ===")
            
            # Convert to DataFrame for better display
            df = pd.DataFrame(hosp_data)
            
            # Display basic info
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            # Display first 5 rows
            print("\nFirst 5 rows:")
            print(df.head())
            
            # Display data types
            print("\nData types:")
            print(df.dtypes)
            
            # Display basic statistics
            print("\nStatistical summary:")
            print(df.describe(include='all'))
            
            # Check for missing values
            missing = df.isnull().sum()
            if missing.any():
                print("\nMissing values:")
                print(missing[missing > 0])
            else:
                print("\nNo missing values found")
                
            # Display class distribution for sig_cancer
            if 'sig_cancer' in df.columns:
                print("\nClass distribution (sig_cancer):")
                print(df['sig_cancer'].value_counts(normalize=True))
                
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    display_full_dataset("data/data.pkl")
