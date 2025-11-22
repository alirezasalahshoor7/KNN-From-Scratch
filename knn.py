import numpy as np
from collections import Counter

# X = a dataset
# x = each data in X that contains some features
# Y = classes for X
# y = each class in Y for x in X

def euclidean_distance(point1, point2):
    # so for each feature we should square the differences then add them up then apply square root
    # point 1 = x in X_test
    # point 2 = x in X_train
    return np.sqrt(np.sum((point1 - point2) ** 2))

class KNN:
    # storing parameters
    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors

    # in knn, we don't have to calculate y_predicted...just need to store data
    def fit(self,X_train,Y_train):
        self.X_train = X_train
        self.Y_train = Y_train

    def _predict(self,x_test):
        # distance calculation for one data in test dataset
        distances = [euclidean_distance(x_test,x_train) for x_train in self.X_train]
        # now we have to store neighbors indices and we interested in just n_neighbors...
        nearest_neighbors_index = np.argsort(distances)[:self.n_neighbors]
        nearest_neighbors_labels = [self.Y_train[i] for i in nearest_neighbors_index]
        # now we have to do the majority vote as the prediction result
        most_common = Counter(nearest_neighbors_labels).most_common(1)
        return most_common[0][0]


    def predict(self,X_test):
        predictions = [self._predict(x_test) for x_test in X_test]
        return predictions






