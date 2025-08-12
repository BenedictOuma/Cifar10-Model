# CIFAR-10 CNN Classification with FastAPI Deployment

## Overview

This project demonstrates building and deploying a **Convolutional Neural Network (CNN)** to classify images from the **CIFAR-10 dataset** using **TensorFlow/Keras**.
The trained model is deployed via **FastAPI** for real-time predictions.

---

## Project Structure

```
.
├── CNN Cifar10.ipynb        # Model training notebook
├── main.py                  # FastAPI deployment script
├── cifar10_cnn_model.keras  # Saved trained model
├── requirements.txt         # Dependencies
├── README.md                # Project documentation
└── sample_images/           # Example test images
```

---

## Dataset

* **Name:** CIFAR-10
* **Classes:** 10 categories (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
* **Size:** 60,000 images (50,000 train / 10,000 test)
* **Image Size:** 32×32 pixels, RGB

---

## Model Architecture

The CNN is built using **TensorFlow/Keras** and consists of:

1. **Convolutional Layers** (32 & 64 filters, 3×3 kernels, ReLU activation)
2. **Max Pooling Layers** (2×2)
3. **Dropout Layers** (to prevent overfitting)
4. **Flatten Layer**
5. **Dense Layers** (Fully connected, ReLU + Softmax for output)

---

## Training

* **Loss Function:** `categorical_crossentropy`
* **Optimizer:** `Adam`
* **Metrics:** `accuracy`
* **Epochs:** Configurable (e.g., 20)
* **Batch Size:** 32

**Model Saving:**

```python
model.save("cifar10_cnn_model.keras")
```

---

## Deployment with FastAPI

### Install Dependencies

```bash
pip install fastapi uvicorn tensorflow pillow numpy
```

### Run the API

```bash
uvicorn main:app --reload
```

### API Endpoints

* **GET /** → Welcome message
* **POST /predict/** → Upload an image file for classification

**Example Request:**

```bash
curl -X POST "http://127.0.0.1:8000/predict/" \
-F "file=@sample_images/airplane.png"
```

**Example Response:**

```json
{
  "class": "airplane"
}
```

---

## Image Preprocessing

* Resized to **32×32** pixels
* Normalized pixel values `[0, 1]`
* Expanded dimensions to match model input `(1, 32, 32, 3)`

---

## Future Improvements

* Add model explainability with Grad-CAM
* Enable batch predictions
* Integrate a frontend UI for uploads
* Deploy to cloud (AWS, GCP, Azure)

---

## Author

**Benedict Ouma**
Data Science Enthusiast | AI & Machine Learning | FastAPI Deployment