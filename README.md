# Face Mask Detection and Alert Mail

A computer-vision project that detects whether a person is wearing a face mask in images or live video. It includes model training, image and webcam detection, a Streamlit interface, and optional email alerts.

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Repository](https://img.shields.io/badge/GitHub-saispandhana-181717?logo=github)](https://github.com/saispandhana/Face-Mask-Detection-and-Alert-Mail)
[![Maintainer](https://img.shields.io/badge/Maintainer-Sai%20Spandhana%20Billupati-success)](https://github.com/saispandhana)

## Maintainer

**Sai Spandhana Billupati**  
GitHub: [@saispandhana](https://github.com/saispandhana)

## Features

- Detects faces and classifies them as **Mask** or **No Mask**.
- Supports individual image processing.
- Supports real-time webcam detection.
- Includes a Streamlit web application.
- Provides model training and evaluation scripts.
- Supports optional email alerts when no mask is detected.

## Technology Stack

- Python
- OpenCV
- TensorFlow and Keras
- MobileNetV2
- Streamlit
- NumPy, Pandas, Matplotlib and scikit-learn
- Caffe-based face detector

## Project Structure

```text
Face-Mask-Detection-and-Alert-Mail/
├── app.py                       # Streamlit application
├── train_mask_detector.py       # Model training
├── detect_mask_image.py         # Image detection
├── detect_mask_video.py         # Webcam/video detection
├── sendmail.py                  # Secure email alert helper
├── face_detector/               # Caffe face detector files
├── dataset/                     # Training images
├── images/                      # Sample images
├── mask_detector.model          # Trained mask model
├── requirements.txt             # Python dependencies
└── .env.example                 # Email configuration template
```

## Installation

Clone the repository:

```bash
git clone https://github.com/saispandhana/Face-Mask-Detection-and-Alert-Mail.git
cd Face-Mask-Detection-and-Alert-Mail
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Run the Streamlit application

```bash
streamlit run app.py
```

### Detect a mask in an image

```bash
python detect_mask_image.py --image images/pic1.jpeg
```

### Run real-time webcam detection

```bash
python detect_mask_video.py
```

### Train the model

```bash
python train_mask_detector.py --dataset dataset
```

## Email Alert Configuration

The project reads email credentials from environment variables. Do not store passwords directly in source files.

Copy the template:

```bash
cp .env.example .env
```

Set these values in your environment or deployment platform:

```text
ALERT_EMAIL_TO=recipient@example.com
ALERT_EMAIL_FROM=sender@gmail.com
ALERT_EMAIL_PASSWORD=your_google_app_password
```

For Gmail, use an app password rather than your normal account password. The `.env` file is excluded through `.gitignore`.

## Model Details

The mask classifier uses transfer learning with MobileNetV2. Face locations are detected using OpenCV's DNN module and a Caffe-based face detector. Detected face regions are resized, preprocessed, and classified by the trained mask model.

## Security Note

An earlier local copy contained hard-coded email credentials. They have been removed from this version. Any credential that was previously exposed should be revoked and replaced before the email feature is used.

## Contribution

Issues and pull requests are welcome in this repository:

[github.com/saispandhana/Face-Mask-Detection-and-Alert-Mail](https://github.com/saispandhana/Face-Mask-Detection-and-Alert-Mail)

## Attribution

This repository is maintained and adapted by **Sai Spandhana Billupati**. The original Face Mask Detection project and related source material were created by [Chandrika Deb](https://github.com/chandrikadeb7/Face-Mask-Detection). Original third-party attribution and license rights remain with their respective owners.

## Credits

- [PyImageSearch](https://www.pyimagesearch.com/)
- [TensorFlow transfer learning tutorial](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [MobileNetV2 paper](https://arxiv.org/abs/1801.04381)
