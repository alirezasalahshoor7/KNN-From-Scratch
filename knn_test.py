import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from knn import KNN

features,targets = load_iris(return_X_y=True)
X_train,X_test,y_train,y_test = train_test_split(features,targets,test_size=0.2, random_state=123)

model = KNN(n_neighbors=5)
model.fit(X_train,y_train)

predictions = model.predict(X_test)

acc = np.equal(predictions,y_test).sum()/len(predictions)
print('Accuracy:',acc*100)

# Accuracy: 96.66666666666667 in my system

