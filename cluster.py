import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

IMG = (160, 160)
BATCH = 32
K = 10  # more clusters than classes gives purer groups
UNLABELED = Path("unclassified")
OUT = Path("data/clusters")

files = sorted(p for p in UNLABELED.glob("*")
               if p.suffix.lower() in [".jpg", ".jpeg", ".png"])
print("Images found:", len(files))
if len(files) < K:
    raise ValueError(f"Put your images in {UNLABELED} first.")

# Pretrained ImageNet features: no trained model is needed yet
extractor = tf.keras.applications.MobileNetV2(
    input_shape=IMG + (3,), include_top=False, pooling="avg", weights="imagenet")


def load_image(path):
    img = Image.open(path).convert("RGB").resize(IMG)
    return np.array(img, dtype="float32")


features = []
for i in range(0, len(files), BATCH):
    batch = np.stack([load_image(p) for p in files[i:i + BATCH]])
    batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch)
    features.append(extractor.predict(batch, verbose=0))
    print(f"Extracting features: {min(i + BATCH, len(files))}/{len(files)}")
features = np.vstack(features)

reduced = PCA(n_components=min(50, len(files)), random_state=42).fit_transform(features)
labels = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(reduced)

if OUT.exists():
    shutil.rmtree(OUT)
for c in range(K):
    folder = OUT / f"cluster_{c}"
    folder.mkdir(parents=True)
    members = [p for p, label in zip(files, labels) if label == c]
    sheet = Image.new("RGB", (500, 500))
    for j, path in enumerate(members):
        shutil.copy2(path, folder / path.name)
        if j < 25:
            thumb = Image.open(path).convert("RGB").resize((100, 100))
            sheet.paste(thumb, ((j % 5) * 100, (j // 5) * 100))
    sheet.save(OUT / f"preview_cluster_{c}.jpg")
    print(f"Cluster {c}: {len(members)} images")

print("Clustering completed. Check the preview images, then edit split.py")