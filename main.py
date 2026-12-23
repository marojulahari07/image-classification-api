import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from keras import layers, models

IMG = (160, 160)
BATCH = 32
DATA = Path("data/dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        DATA / split, image_size=IMG, batch_size=BATCH, shuffle=shuffle, seed=42)


train_ds = load("train", True)
val_ds = load("val", False)
test_ds = load("test", False)
class_names = train_ds.class_names
print("Classes:", class_names)

# Give classes with fewer images more weight
counts = [len(list((DATA / "train" / c).glob("*"))) for c in class_names]
class_weight = {i: sum(counts) / (len(counts) * n) for i, n in enumerate(counts)}

base = tf.keras.applications.MobileNetV2(
    input_shape=IMG + (3,), include_top=False, weights="imagenet")
base.trainable = False

augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)])

inputs = layers.Input(shape=IMG + (3,))
x = augment(inputs)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inputs, outputs)


def train(rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model.fit(train_ds, validation_data=val_ds, epochs=10,
                     class_weight=class_weight)


print("PHASE 1: FEATURE EXTRACTION")
h1 = train(0.001)

print("PHASE 2: FINE-TUNING")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
h2 = train(0.00001)

plt.figure(figsize=(8, 5))
plt.plot(h1.history["accuracy"] + h2.history["accuracy"], label="Training")
plt.plot(h1.history["val_accuracy"] + h2.history["val_accuracy"], label="Validation")
plt.axvline(x=9, linestyle="--", label="Fine-tuning starts")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig(MODEL_DIR / "accuracy_curve.png")
plt.close()

loss, test_acc = model.evaluate(test_ds)
print(f"Test Loss: {loss:.4f}  Test Accuracy: {test_acc:.4f}")

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
print(classification_report(y_true, y_pred, target_names=class_names))

ConfusionMatrixDisplay.from_predictions(
    y_true, y_pred, display_labels=class_names, cmap="Blues")
plt.savefig(MODEL_DIR / "confusion_matrix.png")
plt.close()

model.save(MODEL_DIR / "intel_model.keras")
with open(MODEL_DIR / "class_names.json", "w") as f:
    json.dump(class_names, f)
print("TRAINING COMPLETED. Model saved in", MODEL_DIR)