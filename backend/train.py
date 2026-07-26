import sys
import os

# Ensure the backend directory is in the python path
backend_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, backend_dir)

from services.train_model import train_classifier

if __name__ == "__main__":
    print("--- ImposterX Machine Learning Model Trainer ---")
    try:
        train_classifier()
        print("\n[OK] Model trained and deployed successfully!")
    except Exception as e:
        print(f"\n[FAIL] Model training failed: {e}")
        sys.exit(1)
