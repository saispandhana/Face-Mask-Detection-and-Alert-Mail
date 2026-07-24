import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Step 1: Load the pre-trained model (Keras or scikit-learn)
# For Keras model:
# model = load_model('path/to/your/trained_model.h5')

# For scikit-learn model:
'''
model = joblib.load(r"C:\Users\gadda\Downloads\Face-Mask-Detection-and-Alert-Mail\Face-Mask-Detection-and-Alert-Mail\mask_detector.model")

# Step 2: Load the test data (CSV file)
test_data = pd.read_csv(r"C:\Users\gadda\Downloads\Face-Mask-Detection-and-Alert-Mail\Face-Mask-Detection-and-Alert-Mail\Original Dataset\test.csv")

# Step 3: Preprocess the test data if necessary (e.g., scaling, reshaping)
# Assuming you have to scale or reshape data, do it here

# Step 4: Make predictions using the trained model
predictions = model.predict(test_data)  # For Keras: model.predict(); For scikit-learn: model.predict()

# Step 5: Add the predictions to the test data DataFrame
test_data['Predictions'] = predictions

# Step 6: Generate Bar Chart for Prediction Distribution (e.g., Mask vs No Mask)
plt.figure(figsize=(10, 6))
test_data['Predictions'].value_counts().plot(kind='bar', color=['green', 'red'])
plt.title('Prediction Distribution (Mask vs. No Mask)')
plt.xlabel('Prediction (0: No Mask, 1: Mask)')
plt.ylabel('Frequency')
plt.show()

# Step 7: Generate a Correlation Heatmap
plt.figure(figsize=(12, 8))
correlation_matrix = test_data.corr()  # Correlation of all numerical features
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap of Test Data Features')
plt.show()
'''
import os

# Paths to your dataset folders
with_mask_path = r"C:\Users\gadda\Downloads\Face-Mask-Detection-and-Alert-Mail\Face-Mask-Detection-and-Alert-Mail\dataset\with_mask"
without_mask_path = r"C:\Users\gadda\Downloads\Face-Mask-Detection-and-Alert-Mail\Face-Mask-Detection-and-Alert-Mail\dataset\without_mask"

# Count the number of images
with_mask_count = len(os.listdir(with_mask_path))
without_mask_count = len(os.listdir(without_mask_path))

# Data for plotting
labels = ['With Mask', 'Without Mask']
sizes = [with_mask_count, without_mask_count]
colors = ['#66b3ff', '#ff6666']
explode = (0.1, 0)  # explode the 1st slice (With Mask)

# Plotting pie chart
plt.figure(figsize=(8,8))
plt.pie(sizes, labels=labels, colors=colors, explode=explode, autopct='%1.1f%%', shadow=True, startangle=140)
plt.title('Dataset Distribution: With Mask vs Without Mask')
plt.axis('equal')  # Equal aspect ratio ensures the pie chart is circular
plt.show()


