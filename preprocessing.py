"""Image preprocessing shared by training, evaluation and the web app.

Using ONE function everywhere guarantees that the app prepares images exactly
the way the model saw them during training.
"""
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 128
# The order matters: index 0 = cardboard ... index 4 = plastic
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic"]


def preprocess_image(source):
    """Return a (128, 128, 3) float32 array with pixel values 0-255.

    `source` can be a file path, an uploaded file object or a PIL image.
    Scaling to 0-1 is done by the Rescaling layer INSIDE the model.
    """
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img = ImageOps.exif_transpose(img)   # fix sideways phone photos
    img = img.convert("RGB")             # remove alpha / grayscale
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)
