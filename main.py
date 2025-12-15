import argparse
import os
import sys
from src.preprocessing.etl_pipeline import run_etl
from src.agent.react_agent import LieDetectionAgent

def main():
    parser = argparse.ArgumentParser(description="Multi-Modal Lie Detection System")
    parser.add_argument("--run-etl", action="store_true", help="Run the ETL pipeline first")
    parser.add_argument("--demo", action="store_true", help="Run on a small subset")
    args = parser.parse_args()
    
    # Paths
    raw_dir = "raw_data"
    proc_dir = "processed_data"
    
    # 1. ETL
    if args.run_etl:
        print("\n=== Phase 1: Extract, Transform, Load ===")
        limit = 2 if args.demo else None
        run_etl(raw_dir, proc_dir, limit=limit)
    else:
        print("Skipping ETL (use --run-etl to run it).")
        
    # 2. Agent Inference
    print("\n=== Phase 2 & 3: Agent Inference ===")
    agent = LieDetectionAgent()
    
    # Iterate over processed samples
    train_dir = os.path.join(proc_dir, "train")
    if not os.path.exists(train_dir):
        print(f"No data found in {train_dir}. Please run with --run-etl.")
        return
        
    samples = sorted(os.listdir(train_dir))
    if not samples:
        print("No samples found.")
        return
        
    for sample_name in samples:
        sample_path = os.path.join(train_dir, sample_name)
        if os.path.isdir(sample_path):
            agent.run(sample_path)
            
            if args.demo: # Only run one for demo
                break

if __name__ == "__main__":
    main()
