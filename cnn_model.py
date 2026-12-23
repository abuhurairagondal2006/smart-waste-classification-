"""Step 2: the CNN architecture and the training-only augmentation."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from preprocessing import CLASS_NAMES, IMG_SIZE


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Rescaling(1.0 / 255),                      # pixels 0-255 -> 0-1

        # Block 1: simple patterns (edges, colours)
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),                            # 128 -> 64
        # Block 2: textures
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),                            # 64 -> 32
        # Block 3: parts of objects
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),                            # 32 -> 16
        # Block 4: larger shapes
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),                            # 16 -> 8
        layers.Dropout(0.25),

        layers.Flatten(),                                 # 8*8*128 = 8192 values
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),                              # reduces overfitting
        layers.Dense(len(CLASS_NAMES), activation="softmax"),
    ], name="waste_cnn")

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


# Applied to TRAINING batches only (never to validation, test or app images)
augment = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15, fill_mode="nearest"),
    layers.RandomZoom(0.15, fill_mode="nearest"),
    layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
    layers.RandomContrast(0.15),
], name="augmentation")
