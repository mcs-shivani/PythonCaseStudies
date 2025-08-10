import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def LoadData(Datapath):
    data = pd.read_csv(Datapath)

    df = pd.DataFrame(data)

    print(df.shape)
    print(df.head())

    return df

def SplitData(df):

    X = df.drop(columns = ['Outcome'])

    print(X.shape)

    Scaler = StandardScaler()
    X_scaled = Scaler.fit_transform(X)

    return X_scaled,df

def TrainModel(X, df):


    Model = KMeans(n_clusters = 2, init = 'k-means++', n_init =10, random_state = 42)
    y_kmeans = Model.fit_predict(X)

    print(y_kmeans.shape)

    plt.scatter(X[y_kmeans == 0,0],X[y_kmeans == 0,1],s=100, c='red', label = 'Cluster 0')
    plt.scatter(X[y_kmeans == 1,0],X[y_kmeans == 1,1],s=100, c='blue', label = 'Cluster 1')
    plt.scatter(Model.cluster_centers_[:,0], Model.cluster_centers_[:,1], s = 100, color = 'yellow', label = 'centroid')
    plt.legend()
    plt.show()


def main():
    Data = LoadData("diabetes.csv")
    X,Data = SplitData(Data)
    TrainModel(X,Data)

if __name__ == "__main__":
    main()