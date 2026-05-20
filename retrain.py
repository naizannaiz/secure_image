import subprocess
import os
import sys

def run_script(script_name):
    print(f"\n--- Running {script_name} ---")
    result = subprocess.run([sys.executable, script_name], capture_output=False, text=True)
    if result.returncode != 0:
        print(f"Error running {script_name}")
        return False
    return True

def main():
    print("Starting Automated Re-training Process...")
    
    # 1. Update dataset (extract features from all images)
    if not run_script("main.py"):
        return
        
    # 2. Re-train the model
    if not run_script("train_model.py"):
        return
        
    print("\nRe-training process completed successfully!")
    print("New model saved as 'best_map_model.pkl'.")

if __name__ == "__main__":
    main()
