
import os
import json
import matplotlib.pyplot as plt

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.data_utils import load_mnist_data
from src.model import build_cnn_model


def train_model():

    # Load dataset
    x_train, y_train, x_test, y_test = load_mnist_data()

    # Build CNN model
    model = build_cnn_model()

    # Create models directory
    os.makedirs("models", exist_ok=True)

    os.makedirs("results", exist_ok=True)

    # Early stopping
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    # Save best model
    checkpoint = ModelCheckpoint(
        "models/handwritten_digit_cnn.keras",
        monitor="val_loss",
        save_best_only=True
    )

    # Train model
    history = model.fit(
        x_train,
        y_train,
        epochs=15,
        batch_size=64,
        validation_split=0.1,
        callbacks=[early_stopping, checkpoint]
    )

    # Save final model
    model.save("models/handwritten_digit_cnn.keras")

    # Save training history
    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open("results/training_history.json", "w") as file:
        json.dump(history_data, file, indent=4)

    # Plot accuracy
    plt.figure(figsize=(10, 5))

    plt.plot(history.history["accuracy"], label="Training Accuracy")

    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

    plt.title("CNN Model Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.legend()

    plt.savefig("results/training_accuracy.png")

    plt.show()

    # Plot loss
    plt.figure(figsize=(10, 5))

    plt.plot(history.history["loss"], label="Training Loss")

    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title("CNN Model Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.legend()

    plt.savefig("results/training_loss.png")

    plt.show()

    print("\nModel training completed successfully!")

    print("Model saved inside models/")

    print("Training history saved inside results/")


if __name__ == "__main__":

    train_model()

