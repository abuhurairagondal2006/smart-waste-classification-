"""Step 4: evaluate the saved model and create all graphs."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from tensorflow import keras

from preprocessing import CLASS_NAMES
from prepare_data import RESULTS, ROOT
from train import MODEL_PATH, load_split

SHOTS = ROOT / "screenshots"
THRESHOLD = 0.60   # below this confidence the app says "uncertain"


def save(name):
    plt.tight_layout()
    plt.savefig(SHOTS / name, dpi=130)
    plt.close()


def plot_samples():
    x, y = load_split("train")
    fig, axes = plt.subplots(len(CLASS_NAMES), 5, figsize=(8, 8))
    for row, name in enumerate(CLASS_NAMES):
        for ax, image in zip(axes[row], x[y == row][::20]):
            ax.imshow(image.astype("uint8"))
            ax.set_xticks([]), ax.set_yticks([])
        axes[row][0].set_ylabel(name)
    save("sample_images.png")


def plot_curves():
    history = pd.read_csv(RESULTS / "history.csv")
    epochs = range(1, len(history) + 1)
    for key, title in [("accuracy", "Accuracy"), ("loss", "Loss")]:
        for column, label in [(key, "Training"), ("val_" + key, "Validation")]:
            plt.figure(figsize=(6, 4))
            plt.plot(epochs, history[column])
            plt.title(f"{label} {title}"), plt.xlabel("Epoch"), plt.ylabel(title)
            save(f"{label.lower()}_{key}.png")


def main():
    SHOTS.mkdir(exist_ok=True)
    model = keras.models.load_model(MODEL_PATH)
    plot_samples()
    plot_curves()

    x_test, y_test = load_split("test")
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, verbose=0)
    predicted = probabilities.argmax(axis=1)

    report = classification_report(y_test, predicted, target_names=CLASS_NAMES, digits=3)
    (RESULTS / "classification_report.txt").write_text(report)
    macro = precision_recall_fscore_support(y_test, predicted, average="macro")
    weighted = precision_recall_fscore_support(y_test, predicted, average="weighted")

    matrix = confusion_matrix(y_test, predicted)
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Greens",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"), plt.ylabel("Actual"), plt.title("Confusion Matrix (test set)")
    save("confusion_matrix.png")

    # How does the "uncertain" rule behave?
    def at_threshold(probs, truth):
        sure = probs.max(axis=1) >= THRESHOLD
        return {"answered": float(sure.mean()),
                "accuracy_when_answered": float((probs.argmax(1)[sure] == truth[sure]).mean())}

    x_val, y_val = load_split("validation")
    metrics = {
        "test_images": len(y_test), "test_loss": float(loss), "test_accuracy": float(accuracy),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "threshold": THRESHOLD,
        "validation_threshold": at_threshold(model.predict(x_val, verbose=0), y_val),
        "test_threshold": at_threshold(probabilities, y_test),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(report)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
