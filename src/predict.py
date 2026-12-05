
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

from tensorflow.keras.models import load_model

from src.data_utils import load_mnist_data


def load_trained_model():

    return load_model("models/handwritten_digit_cnn.keras")


def predict_single_digit():

    x_train, y_train, x_test, y_test = load_mnist_data()

    model = load_trained_model()

    sample_index = 10

    image = x_test[sample_index]

    prediction = model.predict(
        np.expand_dims(image, axis=0),
        verbose=0
    )

    predicted_digit = np.argmax(prediction)

    actual_digit = np.argmax(y_test[sample_index])

    confidence = np.max(prediction) * 100

    plt.imshow(image.squeeze(), cmap="gray")

    plt.title(
        f"Actual: {actual_digit} | "
        f"Predicted: {predicted_digit}"
    )

    plt.axis("off")

    plt.show()

    print("Actual Digit:", actual_digit)

    print("Predicted Digit:", predicted_digit)

    print(f"Confidence: {confidence:.2f}%")


def predict_multiple_digits():

    x_train, y_train, x_test, y_test = load_mnist_data()

    model = load_trained_model()

    num_samples = min(10, len(x_test))

    predictions = model.predict(
        x_test[:num_samples],
        verbose=0
    )

    plt.figure(figsize=(12, 5))

    for i in range(num_samples):

        predicted_digit = np.argmax(predictions[i])

        actual_digit = np.argmax(y_test[i])

        plt.subplot(2, 5, i + 1)

        plt.imshow(x_test[i].squeeze(), cmap="gray")

        plt.title(
            f"Actual: {actual_digit}\n"
            f"Predicted: {predicted_digit}"
        )

        plt.axis("off")

    plt.tight_layout()

    plt.show()


def preprocess_custom_image(image_path):

    image = Image.open(image_path).convert("L")

    # Invert image if background is white
    if np.array(image).mean() > 127:

        image = ImageOps.invert(image)

    # Remove background noise
    image = image.point(
        lambda pixel: 255 if pixel > 30 else 0
    )

    # Crop digit
    bbox = image.getbbox()

    if bbox is None:

        raise ValueError("No digit detected in the image.")

    image = image.crop(bbox)

    # Resize while preserving aspect ratio
    image.thumbnail((20, 20))

    # Create 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    # Center the digit
    x_offset = (28 - image.width) // 2

    y_offset = (28 - image.height) // 2

    canvas.paste(image, (x_offset, y_offset))

    # Normalize image
    image_array = np.array(canvas).astype("float32") / 255.0

    # Reshape for CNN
    image_array = image_array.reshape(1, 28, 28, 1)

    return image_array


def predict_custom_image(image_path):

    model = load_trained_model()

    processed_image = preprocess_custom_image(image_path)

    prediction = model.predict(
        processed_image,
        verbose=0
    )

    predicted_digit = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    plt.imshow(processed_image[0].squeeze(), cmap="gray")

    plt.title(f"Predicted Digit: {predicted_digit}")

    plt.axis("off")

    plt.show()

    print("\n========== CUSTOM IMAGE PREDICTION ==========")

    print("Image:", image_path)

    print("Predicted Digit:", predicted_digit)

    print(f"Confidence: {confidence:.2f}%")

    print("=============================================")


if __name__ == "__main__":

    if len(sys.argv) > 1:

        image_path = sys.argv[1]

        if not os.path.exists(image_path):

            print("Error: Image file not found.")

        else:

            predict_custom_image(image_path)

    else:

        print("1. Single MNIST Prediction")

        print("2. Multiple MNIST Predictions")

        choice = input("Enter your choice (1 or 2): ")

        if choice == "1":

            predict_single_digit()

        elif choice == "2":

            predict_multiple_digits()

        else:

            print("Invalid choice!")
