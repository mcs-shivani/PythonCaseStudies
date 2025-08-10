import pandas as pd
from pathlib import Path
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Configuration Details
ARTIFACTS = Path("artifacts_sample")
ARTIFACTS.mkdir(exist_ok= True)
MODEL_PATH = ARTIFACTS / "Diabetes.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def main():
    pipe = joblib.load(MODEL_PATH)

    sample = np.array([[ 6,148,72,35,0,33.6,0.627,50]])

    y_pred = pipe.predict(sample)

    print("Predicted Result is : ", y_pred)
    
if __name__ == "__main__":
    main()