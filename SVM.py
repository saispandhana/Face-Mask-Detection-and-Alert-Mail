from sklearn import svm
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import cross_validate
import os as os
from sklearn.model_selection import cross_val_score
from sklearn import metrics
from sklearn import linear_model
import matplotlib.pyplot as plt 
import seaborn as sns # Importing matplotlib for plotting

###########################
# LOADING TRAINING DATA
###########################
os.chdir(r"C:\Users\gadda\Downloads\Face-Mask-Detection-and-Alert-Mail\Face-Mask-Detection-and-Alert-Mail\Original Dataset")
trainfile = open('train.csv')
for line in trainfile:
    header = line.rstrip().split(',')
    break

y_train = []
X_train_A = []
X_train_B = []

for line in trainfile:
    splitted = line.rstrip().split(',')
    label = int(splitted[0])
    A_features = [float(item) for item in splitted[1:12]]
    B_features = [float(item) for item in splitted[12:]]
    y_train.append(label)
    X_train_A.append(A_features)
    X_train_B.append(B_features)
trainfile.close()

y_train = np.array(y_train)
X_train_A = np.array(X_train_A)
X_train_B = np.array(X_train_B)

def transform_features(x):
    return np.log(1+x)

X_train = transform_features(X_train_A) - transform_features(X_train_B)
model = svm.SVC(probability=True)
model2 = linear_model.LogisticRegression(fit_intercept=False).fit(X_train, y_train)
C = 1.0  # SVM regularization parameter
model = svm.SVC(kernel='rbf', C=C, probability=True).fit(X_train, y_train)

# Logistic regression
p_train1 = model2.predict_proba(X_train)
p_train1 = p_train1[:, 1:2]
precision, recall, thresholds = precision_recall_curve(y_train, p_train1[:, 0])
print("******************Logistic Regression Accuracy******************")
print('AuC score on training data:', roc_auc_score(y_train, p_train1[:, 0]))

# Support vector machine
p_train = model.predict_proba(X_train)
p_train = p_train[:, 1:2]
precision, recall, thresholds = precision_recall_curve(y_train, p_train[:, 0])
print("******************Support vector Machine Accuracy******************")
print('AuC score on training data:', roc_auc_score(y_train, p_train[:, 0]))

###########################
# HISTOGRAMS
###########################
# Plotting histograms for the predicted probabilities of the two models (Logistic Regression and SVM)
plt.figure(figsize=(10, 5))

# Histogram for Logistic Regression predictions
plt.subplot(1, 2, 1)
plt.hist(p_train1, bins=20, color='blue', alpha=0.7, label='Logistic Regression Predictions')
plt.title('Logistic Regression Prediction Probabilities')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')

# Histogram for SVM predictions
plt.subplot(1, 2, 2)
plt.hist(p_train, bins=20, color='green', alpha=0.7, label='SVM Predictions')
plt.title('SVM Prediction Probabilities')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')

# Display both histograms
plt.tight_layout()
plt.show()

###########################
# READING TEST DATA
###########################
testfile = open(r"C:\Users\gadda\Downloads\Face-Mask-Detection-and-Alert-Mail\Face-Mask-Detection-and-Alert-Mail\Original Dataset\test.csv")
for line in testfile:
    break

X_test_A = []
X_test_B = []
for line in testfile:
    splitted = line.rstrip().split(',')
    A_features = [float(item) for item in splitted[0:11]]
    B_features = [float(item) for item in splitted[11:]]
    X_test_A.append(A_features)
    X_test_B.append(B_features)
testfile.close()

X_test_A = np.array(X_test_A)
X_test_B = np.array(X_test_B)

# Transform features in the same way as for training to ensure consistency
X_test = transform_features(X_test_A) - transform_features(X_test_B)

# Compute probabilistic predictions
p_test = model.predict_proba(X_test)
p_test = p_test[:, 1:2]

###########################
# WRITING SUBMISSION FILE
###########################
predfile = open('predictions.csv', 'w+')
predfile.write('Id,Choice\n')
i = 1
for line in p_test:
    x = str(i) + ',' + str(line[0])
    predfile.write(x)
    predfile.write('\n')
    i = i + 1

predfile.close()


# Combine training data into a single array for correlation analysis
# You may want to select only the numeric features (A_features and B_features)
import pandas as pd
train_data = np.concatenate([X_train_A, X_train_B], axis=1)

# Convert to DataFrame for better handling
df_train = pd.DataFrame(train_data)

# Compute correlation matrix
correlation_matrix = df_train.corr()

# Plot the correlation matrix using a heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', cbar=True)
plt.title('Correlation Heatmap of Features')
plt.show()
