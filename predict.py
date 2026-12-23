import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

IMG = (160, 160)
MODEL_PATH = Path("models/intel_model.keras")
CLASS_PATH = Path("models/class_names.json")

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    raise FileNotFoundError("Trained model not found. Run main.py first.")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
class_names = json.loads(CLASS_PATH.read_text())


def predict_image(image_path):
    img = Image.open(image_path).convert("RGB").resize(IMG)
    batch = np.expand_dims(np.array(img, dtype="float32"), axis=0)
    probs = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probs))
    return {"predicted_class": class_names[index],
            "confidence": round(float(probs[index]) * 100, 2)}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "test_image.jpg"
    print(predict_image(path))