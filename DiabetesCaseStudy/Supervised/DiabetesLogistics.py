import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

def LoadData(Datapath):
    data = pd.read_csv(Datapath)

    df = pd.DataFrame(data)

    print(df.shape)
    print(df.head())

    return df

def SplitData(df):

    X = df.drop(columns = ['Outcome'])
    Y = df['Outcome']


    print(X.shape)
    print(X.head())

    print(Y.shape)
    print(Y.head())

    Scaler = StandardScaler()
    X_scaled = Scaler.fit_transform(X)

    return X_scaled,Y,df

def TrainModel(X, Y, df):

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    model = LogisticRegression().fit(X_train,Y_train)
    model.fit(X_train,Y_train)
    y_pred = model.predict(X_test)

    print("Accuracuy is : ", accuracy_score(y_pred, Y_test)*100)
    print("confusion matrix is :\n", confusion_matrix(y_pred, Y_test))

    print("Traing Accuracy : ", model.score(X_train,Y_train))
    print("Testing Accuaracy : ", model.score(X_test,Y_test))

def main():
    Data = LoadData("diabetes.csv")
    X,Y,Data = SplitData(Data)
    TrainModel(X,Y,Data)

if __name__ == "__main__":
    main()