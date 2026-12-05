
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.data_utils import load_mnist_data


def show_sample_images():

    x_train, y_train, x_test, y_test = load_mnist_data()

    plt.figure(figsize=(12, 5))

    for i in range(10):

        plt.subplot(2, 5, i + 1)

        plt.imshow(x_train[i].squeeze(), cmap="gray")

        plt.title(f"Digit: {np.argmax(y_train[i])}")

        plt.axis("off")

    plt.tight_layout()

    plt.savefig("results/sample_images.png")

    plt.show()

    print("Sample images saved successfully!")


def show_digit_distribution():

    x_train, y_train, x_test, y_test = load_mnist_data()

    digit_labels = np.argmax(y_train, axis=1)

    unique_digits, digit_counts = np.unique(
        digit_labels,
        return_counts=True
    )

    plt.figure(figsize=(10, 5))

    sns.barplot(
        x=unique_digits,
        y=digit_counts
    )

    plt.title("MNIST Training Dataset - Digit Distribution")

    plt.xlabel("Digit")

    plt.ylabel("Number of Images")

    plt.savefig("results/digit_distribution.png")

    plt.show()

    print("Digit distribution saved successfully!")


if __name__ == "__main__":

    show_sample_images()

    show_digit_distribution()
