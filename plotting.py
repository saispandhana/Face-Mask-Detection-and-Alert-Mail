import matplotlib.pyplot as plt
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