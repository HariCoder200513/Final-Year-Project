# run_all_client.py - Improved version
import pickle
import subprocess
import time
import sys
import os
import pandas as pd
import argparse
from multiprocessing import Process, Manager
import signal

def run_client(hospital_id: str, server_address: str, mode: str, ready_event, start_event):
    """Run a single client - waits for signal before connecting"""
    ready_event.set()  # Signal that this process is ready
    start_event.wait()  # Wait for main process to signal start
    
    print(f"🏥 Starting client for {hospital_id}...")
    try:
        result = subprocess.run(
            [sys.executable, "client.py", 
             "--hospital", hospital_id,
             "--mode", mode,
             "--server", server_address],
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print(f"❌ {hospital_id} failed: {result.stderr[-500:]}")  # Last 500 chars
        else:
            print(f"✅ {hospital_id} completed")
    except Exception as e:
        print(f"❌ Error with {hospital_id}: {e}")

def get_valid_hospitals(data_path: str = 'data/data.pkl') -> list:
    """Load and filter valid hospitals"""
    with open(data_path, 'rb') as f:
        dataset = pickle.load(f)
    
    hospitals = list(dataset.keys())
    print(f"📊 Found {len(hospitals)} hospitals: {hospitals}")
    
    valid_hospitals = []
    for hospital in hospitals:
        df = pd.DataFrame(dataset[hospital])
        if df['sig_cancer'].nunique() > 1:
            valid_hospitals.append(hospital)
        else:
            print(f"⚠️  Skipping {hospital} - no class variation")
    
    return valid_hospitals

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', default='localhost:8080')
    parser.add_argument('--data', default='data/data.pkl')
    parser.add_argument('--mode', default='federated', choices=['federated', 'free_rider'])
    args = parser.parse_args()
    
    valid_hospitals = get_valid_hospitals(args.data)
    print(f"✅ Will start {len(valid_hospitals)} valid hospitals")
    
    if len(valid_hospitals) < 2:
        print("❌ Need at least 2 hospitals with class variation")
        return
    
    # Use Manager for cross-process events
    manager = Manager()
    ready_events = [manager.Event() for _ in valid_hospitals]
    start_event = manager.Event()
    
    # Start all client processes (they will wait for start_signal)
    processes = []
    for i, hospital in enumerate(valid_hospitals):
        p = Process(
            target=run_client, 
            args=(hospital, args.server, args.mode, ready_events[i], start_event)
        )
        p.start()
        processes.append(p)
    
    # Wait for all processes to signal they're ready
    print("⏳ Waiting for all clients to initialize...")
    for i, ev in enumerate(ready_events):
        ev.wait(timeout=30)  # 30 second timeout per client
        print(f"   {valid_hospitals[i]} ready")
    
    print("🚀 All clients ready! Starting connections simultaneously...")
    start_event.set()  # Signal all clients to connect now
    
    # Wait for completion
    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted, terminating clients...")
        for p in processes:
            p.terminate()
            p.join()
    
    print("✅ All clients completed")

if __name__ == "__main__":
    main()
