"""
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Layer (type)          ┃ Output Shape     ┃  Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ conv2d (Conv2D)       │ (None, 26, 26,   │      320 │
│                       │ 32)              │          │
├───────────────────────┼──────────────────┼──────────┤
│ max_pooling2d         │ (None, 13, 13,   │        0 │
│ (MaxPooling2D)        │ 32)              │          │
├───────────────────────┼──────────────────┼──────────┤
│ conv2d_1 (Conv2D)     │ (None, 11, 11,   │   18,496 │
│                       │ 64)              │          │
├───────────────────────┼──────────────────┼──────────┤
│ max_pooling2d_1       │ (None, 5, 5, 64) │        0 │
│ (MaxPooling2D)        │                  │          │
├───────────────────────┼──────────────────┼──────────┤
│ flatten (Flatten)     │ (None, 1600)     │        0 │
├───────────────────────┼──────────────────┼──────────┤
│ dense (Dense)         │ (None, 128)      │  204,928 │
├───────────────────────┼──────────────────┼──────────┤
│ dropout (Dropout)     │ (None, 128)      │        0 │
├───────────────────────┼──────────────────┼──────────┤
│ dense_1 (Dense)       │ (None, 10)       │    1,290 │
└───────────────────────┴──────────────────┴──────────┘
 Total params: 225,034 (879.04 KB)
 Trainable params: 225,034 (879.04 KB)
 Non-trainable params: 0 (0.00 B)
 
 """


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)


def build_cnn_model():

    model = Sequential([

        # Input layer
        Input(shape=(28, 28, 1)),

        # First Convolutional Layer
        Conv2D(32, (3, 3), activation="relu"),

        # First Pooling Layer
        MaxPooling2D((2, 2)),

        # Second Convolutional Layer
        Conv2D(64, (3, 3), activation="relu"),

        # Second Pooling Layer
        MaxPooling2D((2, 2)),

        # Flatten Layer
        Flatten(),

        # Fully Connected Layer
        Dense(128, activation="relu"),

        # Dropout Layer
        Dropout(0.3),

        # Output Layer
        Dense(10, activation="softmax")

    ])

    # Compile the model
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_cnn_model()

    model.summary()
