
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

from src.data_utils import load_mnist_data


def evaluate_model():

    # Load test dataset
    x_train, y_train, x_test, y_test = load_mnist_data()

    # Load trained model
    model = load_model("models/handwritten_digit_cnn.keras")

    # Evaluate model
    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=1
    )

    print("\n========== MODEL EVALUATION ==========")

    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    print(f"Test Loss: {test_loss:.4f}")

    # Predict test images
    predictions = model.predict(x_test, verbose=1)

    predicted_labels = np.argmax(predictions, axis=1)

    actual_labels = np.argmax(y_test, axis=1)

    # Classification report
    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            actual_labels,
            predicted_labels
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        actual_labels,
        predicted_labels
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title("CNN Confusion Matrix")

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.savefig("results/confusion_matrix.png")

    plt.show()

    # Find misclassified images
    incorrect_indices = np.where(
        predicted_labels != actual_labels
    )[0]

    print("\nTotal Misclassified Images:", len(incorrect_indices))

    # Display misclassified images
    num_images = min(10, len(incorrect_indices))

    if num_images > 0:

        plt.figure(figsize=(12, 5))

        for i in range(num_images):

            index = incorrect_indices[i]

            plt.subplot(2, 5, i + 1)

            plt.imshow(x_test[index].squeeze(), cmap="gray")

            plt.title(
                f"Actual: {actual_labels[index]}\n"
                f"Predicted: {predicted_labels[index]}"
            )

            plt.axis("off")

        plt.tight_layout()

        plt.savefig("results/misclassified_images.png")

        plt.show()

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":

    evaluate_model()
