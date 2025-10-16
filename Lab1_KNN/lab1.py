import sklearn
import pyod
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pyod.utils.data import generate_data
from pyod.models.knn import KNN
from sklearn.metrics import confusion_matrix, roc_curve, auc

#Ex1
X_train, X_test, y_train, y_test = generate_data(n_train=400, n_test=100, n_features=2,contamination=0.1)

plt.figure(figsize=(8,6))
plt.scatter(X_train[y_train==0,0],X_train[y_train==0,1],c='blue',label='Normal')
plt.scatter(X_train[y_train==1,0],X_train[y_train==1,1],c='red',label='Outlier')
plt.title("Ex1: Training Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

#Ex2
print('EX2: \n\n')
model=KNN(contamination=0.1)
model.fit(X_train)

y_train_pred=model.labels_
y_test_pred=model.predict(X_test)
y_test_scores=model.decision_function(X_test)

#Plot the TRUE test labels
plt.figure(figsize=(8,6))
plt.scatter(X_test[y_test==0, 0], X_test[y_test==0, 1], c='blue', label='True Normal')
plt.scatter(X_test[y_test==1, 0], X_test[y_test==1, 1], c='red', label='True Outlier')
plt.title("Ex2: Actual Test Data (Ground Truth)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

#Plot the predictions of the model
plt.figure(figsize=(8,6))
plt.scatter(X_test[y_test_pred==0, 0], X_test[y_test_pred==0, 1], c='green', label='Predicted Normal')
plt.scatter(X_test[y_test_pred==1, 0], X_test[y_test_pred==1, 1], c='orange', label='Predicted Outlier')
plt.title("EX2: KNN Model Predictions on Test Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

cm=confusion_matrix(y_test,y_test_pred)
TN,FP,FN,TP=cm.ravel()

print("Confusion Matrix:\n", cm)
print(f"TN={TN}, FP={FP}, FN={FN}, TP={TP}")

TPR=TP/(TP+FN)
TNR=TN/(TN+FP)
FPR=FP/(FP+TN)
BA=(TPR+TNR)/2
print(f'TPR={TPR}, TNR={TNR}, FPR={FPR}, BA={BA}')

#print(help(roc_curve))

fpr,tpr,thresholds=roc_curve(y_test,y_test_scores)
roc_auc=auc(fpr,tpr)

plt.figure()
plt.plot(fpr,tpr,label=f"ROC curve (area = {roc_auc:.2f})")
plt.plot([0, 1],[0, 1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("Ex2: ROC Curve for KNN Anomaly Detector")
plt.legend()
plt.grid(True)
plt.show()

#Ex3
print('Ex3: \n\n')
X_train,_,y_train,_=generate_data(n_train=1000,n_test=0,n_features=1,contamination=0.1,)
X_train = X_train.ravel()

mean=np.mean(X_train)
std=np.std(X_train)

z_scores=np.abs((X_train-mean)/std)
#print(f'Z score={z_scores}')

contamination=0.1
threshold=np.quantile(z_scores,1-contamination)
print(f"Z-score threshold = {threshold:.3f}")

y_pred_z=(z_scores > threshold).astype(int)

cm=confusion_matrix(y_train, y_pred_z)
TN,FP,FN,TP=cm.ravel()

TPR=TP/(TP+FN)
TNR=TN/(TN+FP)
BA=(TPR+TNR)/2
print(f'TPR_zscore={TPR}, TNR_zscore={TNR}, BA_zscore={BA}')

#Ex4
print('Ex4: \n\n')
d=2
miu=np.array([2.0,-2.0])
S=np.array([[1.1,0.5],[0.5,1.3]])

L=np.linalg.cholesky(S)

#create train, test data
n_train=1000
contamination=0.1
n_out=int(np.round(contamination*n_train))
n_in=n_train-n_out

#Create random samples from a normal distribution N(0,I)
x_in=np.random.standard_normal(size=(n_in,d))
#Transform the values into a N(miu,S)
y_in=x_in@L.T+miu

#Create outliers by drawing from a distribution with a higher covariance
x_out=np.random.standard_normal(size=(n_out,d))
y_out=(x_out@(3.0*L).T)+miu

#Combine the data with the labels
X=np.vstack([y_in,y_out])
y=np.hstack([np.zeros(n_in,dtype=int),np.ones(n_out,dtype=int)])

#Shuffle the data
perm=np.random.permutation(n_train)
X=X[perm]
y=y[perm]

#Compute Multivariate Z-score
miu_hat=X.mean(axis=0)
S_hat=np.cov(X,rowvar=False)
S_inv=np.linalg.inv(S_hat)

diff=X-miu_hat
z_scores=np.sqrt(np.sum(diff@S_inv*diff,axis=1))

#Threshold
threshold=np.quantile(z_scores,1-contamination)
print(f"Z-score threshold (Multivariate) = {threshold:.3f}")

y_pred=(z_scores>threshold).astype(int)
#Confusion and BA
cm=confusion_matrix(y,y_pred)
TN,FP,FN,TP=cm.ravel()

TPR=TP/(TP+FN)
TNR=TN/(TN+FP)
BA=(TPR+TNR)/2

print('Confusion Matrix:\n', cm)
print(f"TN={TN}, FP={FP}, FN={FN}, TP={TP}")

#Plot the data
plt.figure(figsize=(8,6))
plt.scatter(X[y==0,0], X[y==0,1], c='blue', label='True Normal')
plt.scatter(X[y==1,0], X[y==1,1], c='red', label='True Outlier')
plt.title("Ex4: Actual (Multivariate) Training Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(X[y_pred==0,0], X[y_pred==0,1], c='green', label='Predicted Normal')
plt.scatter(X[y_pred==1,0], X[y_pred==1,1], c='orange', label='Predicted Outlier')
plt.title("Ex4: Predictions from Mahalanobis Z-scores")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()