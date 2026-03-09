"""
One-click setup: Generate dataset and train model.
Run this before starting the Streamlit app.
"""

import subprocess
import sys

def main():
    print("Student Performance Prediction - Setup\n")
    print("Step 1: Generating dataset...")
    subprocess.run([sys.executable, "generate_dataset.py"], check=True)
    print("\nStep 2: Training ML model...")
    subprocess.run([sys.executable, "train_model.py"], check=True)
    print("\nSetup complete! Run: streamlit run app.py")

if __name__ == "__main__":
    main()
