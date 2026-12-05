# 🔢 Handwritten Digit Recognition Using CNN

![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep_Learning-orange?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-CNN-red?style=for-the-badge&logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue?style=for-the-badge)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-Model_Evaluation-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github&logoColor=white)

**Can a computer recognize handwritten digits just like humans? Let's find out using Deep Learning!**

A Deep Learning project that uses a **Convolutional Neural Network (CNN)** to recognize handwritten digits (0–9) from the MNIST dataset.

The model is developed using TensorFlow and Keras and achieves **99.26% test accuracy** on the MNIST test dataset.

🔗 **GitHub Repository:** [Handwritten Digit Recognition Using CNN](https://github.com/aditijamkar-04/Handwritten-Digit-Recognition-CNN)

---

## 🌟 Project Overview

Handwritten digit recognition is a fundamental computer vision problem in which a computer learns to identify numerical digits from images.

Although humans can easily recognize handwritten numbers, computers need to learn visual patterns such as edges, curves, shapes, and other features to identify them correctly.

I developed this project to understand how Deep Learning and Convolutional Neural Networks can be used for image classification.

The project uses the **MNIST handwritten digit dataset**, which contains 70,000 grayscale images of handwritten digits from 0 to 9.

A CNN model is trained to recognize these digits and classify them into one of ten categories.

In addition to evaluating the model on test images, the project also supports predictions on custom handwritten digit images.

---

## ✨ Features at a Glance

| **Feature** | **Description** |
|---|---|
| 📂 MNIST Dataset | Load 60,000 training and 10,000 testing images |
| 🔍 Data Exploration | Visualize sample handwritten digits |
| 📊 Digit Distribution | Analyze the distribution of digit classes |
| 🧹 Data Preprocessing | Normalize pixel values and reshape image data |
| 🧠 CNN Architecture | Build a Convolutional Neural Network |
| ⚙️ Model Training | Train the CNN using TensorFlow and Keras |
| ⏹️ Early Stopping | Stop training when validation loss stops improving |
| 💾 Model Checkpointing | Save the best-performing model |
| 📈 Performance Visualization | Plot training and validation accuracy and loss |
| 📋 Model Evaluation | Generate classification reports and confusion matrices |
| 🔎 Error Analysis | Identify incorrectly classified images |
| 🔢 Digit Prediction | Predict single and multiple MNIST images |
| 🖼️ Custom Image Prediction | Recognize digits from custom handwritten images |

---

## 📸 Project Visualizations

The following visualizations are generated during dataset exploration, model training, and evaluation.

### 1. Sample Handwritten Images

Displays sample handwritten digits from the MNIST training dataset.

![Sample Images](results/sample_images.png)

### 2. Digit Distribution

Shows the number of training images available for each digit class.

![Digit Distribution](results/digit_distribution.png)

### 3. Training Accuracy

Compares training accuracy and validation accuracy across epochs.

![Training Accuracy](results/training_accuracy.png)

### 4. Training Loss

Shows how training loss and validation loss change during model training.

![Training Loss](results/training_loss.png)

### 5. Confusion Matrix

Visualizes the actual and predicted digit classifications on the test dataset.

![Confusion Matrix](results/confusion_matrix.png)

### 6. Misclassified Images

Displays examples of handwritten digits that the model incorrectly classified.

![Misclassified Images](results/misclassified_images.png)

### 7. Custom Handwritten Digit Prediction

The model was also tested using a custom handwritten digit image.

![Custom Digit](custom_images/digit_5.png)

**Prediction Result:**

- Actual Digit: 5
- Predicted Digit: 5
- Prediction Confidence: 99.85%

*The confidence value represents the model's predicted probability for the selected class, not a guarantee of correctness.*

---

## ⚙️ How It Works

The project follows a Deep Learning workflow to process handwritten digit images and generate predictions.

### 🔄 Project Workflow

```mermaid
flowchart TD
    A["Load MNIST Dataset"] --> B["Explore Dataset"]
    B --> C["Preprocess Images"]
    C --> D["Build CNN Architecture"]
    D --> E["Train CNN Model"]
    E --> F["Validate Model"]
    F --> G["Save Trained Model"]
    G --> H["Evaluate on Test Dataset"]
    H --> I["Generate Predictions"]
    I --> J["Display Predicted Digit"]
```

### 🧪 Input Image Processing

Each MNIST image is a grayscale image with dimensions of 28 × 28 pixels.

The preprocessing steps include:

1. Reshaping images into the required CNN input format.
2. Converting pixel values into floating-point numbers.
3. Normalizing pixel values from 0–255 to 0–1.
4. Converting digit labels into one-hot encoded vectors.

These steps prepare the images and labels for CNN training.

---

## 🧠 CNN Architecture

The project uses a Convolutional Neural Network to automatically learn important visual features from handwritten digit images.

### 🏗️ Model Architecture

| **Layer** | **Configuration** | **Purpose** |
|---|---|---|
| Input Layer | 28 × 28 × 1 | Accept grayscale images |
| Conv2D | 32 filters, 3 × 3 | Extract basic image features |
| MaxPooling2D | 2 × 2 | Reduce feature map dimensions |
| Conv2D | 64 filters, 3 × 3 | Learn more complex features |
| MaxPooling2D | 2 × 2 | Reduce spatial dimensions |
| Flatten | — | Convert feature maps into a vector |
| Dense | 128 neurons, ReLU | Learn classification patterns |
| Dropout | 30% | Help reduce overfitting |
| Output Layer | 10 neurons, Softmax | Predict one of ten digit classes |

**Total Trainable Parameters: 225,034**

### 🔍 Why CNN?

A Convolutional Neural Network is particularly useful for image classification because it can automatically learn spatial patterns from images.

Instead of manually extracting image features, CNN learns features such as edges, curves, and shapes during training.

### ⚡ Activation Functions

- **ReLU:** Used in hidden layers to introduce non-linearity.
- **Softmax:** Used in the output layer to calculate probabilities for all ten digit classes.

### ⚙️ Model Configuration

| **Parameter** | **Value** |
|---|---|
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Batch Size | 64 |
| Maximum Epochs | 15 |
| Validation Split | 10% |
| Early Stopping Patience | 3 |
| Dropout Rate | 0.3 |

*Early Stopping monitors validation loss and restores the best model weights.*

---

## 📊 Model Performance

The trained CNN model was evaluated using the MNIST test dataset.

### 🏆 Evaluation Results

| **Metric** | **Result** |
|---|---:|
| Dataset | MNIST |
| Training Images | 60,000 |
| Testing Images | 10,000 |
| Number of Classes | 10 |
| Test Accuracy | **99.26%** |
| Test Loss | 0.0249 |
| Correct Predictions | 9,926 |
| Misclassified Images | 74 |

### 📌 Custom Image Prediction

| **Metric** | **Result** |
|---|---|
| Input Image | Custom handwritten digit |
| Actual Digit | 5 |
| Predicted Digit | 5 |
| Prediction Confidence | 99.85% |

*Results are from the current training run. Custom image prediction results depend on image quality and preprocessing.*

---

## 🛠️ Technology Stack

| **Category** | **Technologies** |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | TensorFlow |
| Neural Network API | Keras |
| Model Architecture | Convolutional Neural Network (CNN) |
| Dataset | MNIST |
| Numerical Computing | NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Model Evaluation | Scikit-learn |
| Image Processing | Pillow |
| Model Storage | Keras (.keras) |
| Version Control | Git, GitHub |

---

## 🧩 Project Structure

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

### 📁 Important Files

| **File** | **Description** |
|---|---|
| `data_utils.py` | Loads and preprocesses MNIST data |
| `explore.py` | Generates dataset visualizations |
| `model.py` | Defines and compiles the CNN architecture |
| `train.py` | Trains the CNN model and saves training history |
| `evaluate.py` | Evaluates model performance |
| `predict.py` | Performs predictions on MNIST and custom images |
| `handwritten_digit_cnn.keras` | Saved trained CNN model |

---

## 🚀 Getting Started

Follow these steps to run the project on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/aditijamkar-04/Handwritten-Digit-Recognition-CNN.git
```

### 2. Navigate to the Project Folder

```bash
cd Handwritten-Digit-Recognition-CNN
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** The MNIST dataset is downloaded automatically the first time the dataset-loading function is executed, if it is not already available locally.

---

## ▶️ How to Run

### 1. Explore the Dataset

```bash
python -m src.explore
```

Displays sample images and digit distribution.

### 2. View CNN Architecture

```bash
python -m src.model
```

Displays the CNN model summary.

### 3. Train the Model

```bash
python -m src.train
```

Trains the CNN model and saves the trained model and training visualizations.

### 4. Evaluate the Model

```bash
python -m src.evaluate
```

Evaluates the model using test data and generates a classification report and confusion matrix.

### 5. Make Single Digit Predictions

```bash
python -m src.predict
```

Select option 1 to predict a single MNIST test image.

### 6. Make Multiple Digit Predictions

```bash
python -m src.predict
```

Select option 2 to visualize predictions on multiple MNIST images.

### 7. Predict a Custom Handwritten Digit

```bash
python -m src.predict custom_images/digit_5.png
```

The model preprocesses the custom image and predicts the handwritten digit.

**Tip:** The trained `.keras` model is already included in the repository, so you can run predictions without training the model again.

---

## 🧠 Challenges and Learning Outcomes

Building this project helped me understand how Deep Learning can solve image classification problems.

Some of the key concepts I explored:

- Understanding the MNIST dataset and image dimensions.
- Preprocessing grayscale images for CNN input.
- Understanding convolution and pooling operations.
- Building a CNN architecture using TensorFlow and Keras.
- Understanding activation functions such as ReLU and Softmax.
- Training a neural network using the Adam optimizer.
- Applying Early Stopping to monitor validation loss.
- Evaluating model performance using accuracy and classification metrics.
- Understanding confusion matrices and misclassified predictions.
- Processing custom handwritten images using Pillow.
- Saving and loading trained models for prediction.

**My biggest takeaway:** CNNs can automatically learn meaningful visual features from images, making them powerful tools for computer vision tasks.

---

## 🔮 Future Improvements

- Improve custom image preprocessing for different handwriting styles.
- Build a web application using Flask or Streamlit.
- Add real-time handwritten digit recognition.
- Experiment with deeper CNN architectures.
- Improve model generalization on custom handwritten images.
- Build an interactive digit-drawing interface.
- Deploy the trained model as a web-based application.

---

## 👩‍💻 About the Project

This project was developed as a hands-on exploration of Deep Learning and Computer Vision.

It helped strengthen my understanding of:

- Python programming.
- Deep Learning fundamentals.
- Convolutional Neural Networks.
- TensorFlow and Keras.
- Image preprocessing and visualization.
- Model training and evaluation.
- Prediction and error analysis.
- Git and GitHub.

**Thanks for visiting! ⭐ If you find this project interesting, feel free to explore the repository.**
