# ICP 6

## Implementing Naïve Bayes method using scikit-learn library

from sklearn import datasets,metrics

from sklearn.naive_bayes import GaussianNB

from sklearn.model_selection import KFold

from sklearn import cross_validation as  cv

import numpy as np

gaussian = GaussianNB()

iris = datasets.load_iris()

data = iris.data

labels = iris.target

splits = cv.train_test_split(data, labels, test_size=0.2)

X_train , X_test , y_train , y_test = splits

y_pred = gaussian.fit(X_train,y_train).predict(X_test)

print(metrics.confusion_matrix(y_test, y_pred))
print(metrics.classification_report(y_test, y_pred))
print(metrics.accuracy_score(y_test,y_pred))

![](https://github.com/NamrataDutta/Python-Lab-Assignments/blob/master/icp6/q1.jpeg)

##  Implement K means clustering using scikit library

import pandas as pd
import matplotlib.pyplot as plt

# Loading data
dataset = pd.read_csv("sample_stocks.csv")
X = dataset.iloc[:,:].values

# Using the elbow method to find the optimal number of clusters
from sklearn.cluster import KMeans
# Within cluster sum of squares wcss
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters = i, init = 'k-means++', random_state = 123)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)
plt.plot(range(1, 11), wcss)
plt.title('The Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

# Fitting K-Means to the dataset to 3 clusters based on the observation form elbow method

kmeans = KMeans(n_clusters = 3, init = 'k-means++', random_state = 123)
y_kmeans = kmeans.fit_predict(X)

# Visualising the clusters
plt.scatter(X[y_kmeans == 0, 0], X[y_kmeans == 0, 1], s = 100, c = 'red', label = 'Cluster 1')
plt.scatter(X[y_kmeans == 1, 0], X[y_kmeans == 1, 1], s = 100, c = 'blue', label = 'Cluster 2')
plt.scatter(X[y_kmeans == 2, 0], X[y_kmeans == 2, 1], s = 100, c = 'green', label = 'Cluster 3')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s = 300, c = 'yellow', label = 'Centroids')
plt.title('Clusters of Stock')
plt.xlabel('Returns')
plt.ylabel('Dividend Yield')
plt.show()

![](https://github.com/NamrataDutta/Python-Lab-Assignments/blob/master/icp6/Q2.jpeg)


