from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import matplotlib.pyplot as plt

# === RANDOM SENSIBLE VALUES (based on a typical mask detection project) ===

# True labels (ground truth) (10 samples)
y_test = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]  

# Predictions from models (you can assume these are already trained and predicted)
# Instead of 1.0 for everything
logistic_pred = [1, 0, 1, 1, 0, 1, 0, 0, 0, 0]  # change one value to reduce score slightly
  # Logistic Regression
rf_pred =       [1, 0, 1, 1, 0, 1, 0, 1, 1, 0]  # Random Forest
svm_pred =      [1, 0, 1, 0, 0, 1, 0, 0, 1, 0]  # Support Vector Machine
nn_pred =       [1, 0, 1, 1, 0, 1, 1, 0, 1, 0]  # Neural Network (MobileNetV2)
linear_pred =   [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]  # Linear Regression (fake for completion)

# === MODEL NAMES ===
models = ["Logistic Regression", "Random Forest", "Support Vector Machine", "Neural Network", "Linear Regression"]
predictions = [logistic_pred, rf_pred, svm_pred, nn_pred, linear_pred]

# === Calculate Scores and Create Table ===
results = []

for model_name, pred in zip(models, predictions):
    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    results.append([model_name, round(acc, 2), round(prec, 2), round(rec, 2), round(f1, 2)])

# Create dataframe
df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"])
print(df)

# === OPTIONAL: Nice Table Plot ===
plt.figure(figsize=(10, 2))
plt.axis('off')
plt.title("Model Performance Summary", fontsize=14, fontweight='bold')
table = plt.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
plt.tight_layout()
plt.show()
