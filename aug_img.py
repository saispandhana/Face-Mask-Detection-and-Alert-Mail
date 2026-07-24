from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import matplotlib.pyplot as plt
import os
sample_dir = r"C:\Users\gadda\Downloads\Face-Mask-Detection-and-Alert-Mail\Face-Mask-Detection-and-Alert-Mail\dataset\with_mask"
# Use ImageDataGenerator with augmentations
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

# Load a sample image to apply augmentation on
img_path = os.path.join(sample_dir, os.listdir(sample_dir)[0])  # take any 1 image
image = load_img(img_path, target_size=(224, 224))
image = img_to_array(image)
image = image.reshape((1,) + image.shape)

# Generate and plot augmented images
plt.figure(figsize=(10, 10))
i = 0
for batch in datagen.flow(image, batch_size=1):
    plt.subplot(3, 3, i + 1)
    plt.imshow(batch[0].astype('uint8'))
    plt.axis('off')
    i += 1
    if i == 9:
        break
plt.suptitle("Sample Data Augmentation", fontsize=16)
plt.tight_layout()
plt.show()