"""Step 3: train the CNN. The best model (lowest validation loss) is saved."""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from cnn_model import augment, build_model
from preprocessing import CLASS_NAMES, preprocess_image
from prepare_data import DATASET, RESULTS, ROOT, SEED

BATCH_SIZE = 32
MAX_EPOCHS = 60
MODEL_PATH = ROOT / "model" / "waste_classifier.keras"


def load_split(split):
    """Load one split into memory using the same preprocessing as the app."""
    images, labels = [], []
    for index, label in enumerate(CLASS_NAMES):
        for path in sorted((DATASET / split / label).glob("*.jpg")):
            images.append(preprocess_image(path))
            labels.append(index)
    return np.stack(images), np.array(labels)


def make_datasets():
    x_train, y_train = load_split("train")
    x_val, y_val = load_split("validation")
    train = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
             .shuffle(len(x_train), seed=SEED)
             .batch(BATCH_SIZE)
             .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
             .prefetch(tf.data.AUTOTUNE))
    val = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(BATCH_SIZE)
    return train, val


def make_callbacks():
    MODEL_PATH.parent.mkdir(exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss",
                                        save_best_only=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=4, min_lr=1e-5, verbose=1),
    ]


def main():
    keras.utils.set_random_seed(SEED)
    train, val = make_datasets()
    model = build_model()
    model.summary()
    history = model.fit(train, validation_data=val, epochs=MAX_EPOCHS,
                        callbacks=make_callbacks(), verbose=2)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(history.history).to_csv(RESULTS / "history.csv", index=False)


if __name__ == "__main__":
    main()
