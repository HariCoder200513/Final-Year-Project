# run_all_clients.py
import pickle
import subprocess
import time
import sys
from multiprocessing import Process
import os

def run_client(hospital_id, server_address="localhost:8080"):
    """Run a single client"""
    print(f"🏥 Starting client for {hospital_id}...")
    try:
        subprocess.run([
            sys.executable, "client.py", 
            "--hospital", hospital_id,
            "--server", server_address
        ])
    except Exception as e:
        print(f"❌ Error with {hospital_id}: {e}")

def main():
    # Load dataset to get all hospital IDs
    with open('data/data.pkl', 'rb') as f:
        dataset = pickle.load(f)
    
    hospitals = list(dataset.keys())
    print(f"📊 Found {len(hospitals)} hospitals: {hospitals}")
    
    # Check for any hospitals with no class variation
    valid_hospitals = []
    for hospital in hospitals:
        df = pd.DataFrame(dataset[hospital])
        if df['sig_cancer'].nunique() > 1:
            valid_hospitals.append(hospital)
        else:
            print(f"⚠️  Skipping {hospital} - no class variation")
    
    print(f"✅ Will start {len(valid_hospitals)} valid hospitals")
    
    # Start all clients as separate processes
    processes = []
    for hospital in valid_hospitals:
        p = Process(target=run_client, args=(hospital,))
        p.start()
        processes.append(p)
        time.sleep(1)  # Small delay between starts
    
    # Wait for all to complete
    for p in processes:
        p.join()
    
    print("✅ All clients completed")

if __name__ == "__main__":
    import pandas as pd
    main()