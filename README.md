# Handwritten Digit Recognition using CNN

A Deep Learning project that recognizes handwritten digits (0 to 9) using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## Project Overview

This project uses TensorFlow and Keras to build, train, and evaluate a CNN model for handwritten digit classification. It also supports predictions on custom handwritten digit images.

## Project Results

| Metric | Result |
|---|---:|
| Dataset | MNIST |
| Training Images | 60,000 |
| Testing Images | 10,000 |
| Number of Classes | 10 |
| Test Accuracy | **99.26%** |
| Test Loss | 0.0249 |
| Misclassified Images | 74 |
| Custom Digit Prediction | 5 |
| Custom Prediction Confidence | 99.85% |

*Results are from the current training run.*

## CNN Architecture

The model contains:

1. Input Layer (28 × 28 × 1)
2. Conv2D (32 filters, 3 × 3)
3. MaxPooling2D (2 × 2)
4. Conv2D (64 filters, 3 × 3)
5. MaxPooling2D (2 × 2)
6. Flatten
7. Dense (128 neurons, ReLU)
8. Dropout (30%)
9. Output Layer (10 neurons, Softmax)

**Total Trainable Parameters:** 225,034

## Technologies Used

- Python
- TensorFlow and Keras
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow

## Project Structure

```text
Handwritten-Digit-Recognition-CNN/
│
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   ├── explore.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── handwritten_digit_cnn.keras
│
├── results/
│   ├── sample_images.png
│   ├── digit_distribution.png
│   ├── training_accuracy.png
│   ├── training_loss.png
│   ├── training_history.json
│   ├── confusion_matrix.png
│   └── misclassified_images.png
│
├── custom_images/
│   └── digit_5.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Handwritten-Digit-Recognition-CNN
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Explore the dataset

```bash
python -m src.explore
```

### 2. View the CNN architecture

```bash
python -m src.model
```

### 3. Train the model

```bash
python -m src.train
```

### 4. Evaluate the model

```bash
python -m src.evaluate
```

### 5. Make predictions

```bash
python -m src.predict
```

### 6. Predict a custom handwritten digit

```bash
python -m src.predict custom_images/digit_5.png
```

**Note:** The first dataset loading operation downloads MNIST automatically if it is not already available locally.

## Features

- MNIST dataset loading and preprocessing
- Image normalization and one-hot encoding
- CNN architecture implementation
- Model training with Early Stopping
- Best-model checkpointing
- Training accuracy and loss visualization
- Classification report
- Confusion matrix
- Misclassified image analysis
- Single and multiple digit predictions
- Custom handwritten image prediction

## Future Improvements

- Improve custom image preprocessing
- Build a web application using Flask or Streamlit
- Add real-time digit recognition
- Experiment with different CNN architectures
- Improve generalization on different handwriting styles

## Author

Artificial Intelligence and Data Science Engineering Student

## License

This project is intended for educational and learning purposes.
