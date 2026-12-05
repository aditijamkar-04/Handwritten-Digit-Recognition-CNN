
import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical


def load_mnist_data():

    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Reshape images
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    # Normalize pixel values
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    return x_train, y_train, x_test, y_test


def get_data_summary():

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    print("\n========== MNIST DATASET SUMMARY ==========")

    print("Training Images:", x_train.shape)
    print("Training Labels:", y_train.shape)

    print("Testing Images:", x_test.shape)
    print("Testing Labels:", y_test.shape)

    print("Number of Classes:", len(np.unique(y_train)))

    print("Image Dimensions:", x_train.shape[1:])

    print("Pixel Value Range:", x_train.min(), "to", x_train.max())

    print("===========================================")
