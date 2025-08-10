import pandas as pd
from pathlib import Path
import joblib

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

def Diabetes(Datapath):
    df = pd.read_csv(Datapath)
    #print(df.head())

    X = df.drop(columns=['Outcome'])
    Y = df['Outcome']

    X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size= TEST_SIZE,random_state=RANDOM_STATE)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression())
    ])

    pipe.fit(X_train, Y_train)
    Y_pred = pipe.predict(X_test)

    print("Accuracy Score : ", accuracy_score(Y_test,Y_pred)*100)
    print("Confusion matrix is : \n", confusion_matrix(Y_test, Y_pred))

    joblib.dump(pipe,MODEL_PATH)

def main():
    Diabetes("diabetes.csv")
    
if __name__ == "__main__":
    main()