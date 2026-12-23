import random
import shutil
from pathlib import Path

# EDIT after viewing the previews. Use: forest, sea, building, street or skip
CLUSTER_NAMES = {
    0: "street",
    1: "sea",
    2: "building",
    3: "forest",
    4: "sea",
    5: "forest",
    6: "building",
    7: "street",
    8: "sea",
    9: "forest",
}

CLASSES = ["building", "forest", "sea", "street"]
CLUSTERS = Path("data/clusters")
OUT = Path("data/dataset")
SPLIT = (0.8, 0.1, 0.1)
random.seed(42)

if any(name not in CLASSES + ["skip"] for name in CLUSTER_NAMES.values()):
    raise SystemExit("Fill in every name in CLUSTER_NAMES first.")

by_class = {name: [] for name in CLASSES}
for cid, name in CLUSTER_NAMES.items():
    if name != "skip":
        by_class[name].extend(sorted(
            p for p in (CLUSTERS / f"cluster_{cid}").glob("*")
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]))

short = [name for name, files in by_class.items() if len(files) < 10]
if short:
    raise SystemExit(f"Fewer than 10 images for: {short}")

if OUT.exists():
    shutil.rmtree(OUT)

for name, files in by_class.items():
    random.shuffle(files)
    n = len(files)
    n_train, n_val = int(n * SPLIT[0]), int(n * SPLIT[1])
    parts = {"train": files[:n_train],
             "val": files[n_train:n_train + n_val],
             "test": files[n_train + n_val:]}
    for split, items in parts.items():
        folder = OUT / split / name
        folder.mkdir(parents=True, exist_ok=True)
        for p in items:
            shutil.copy2(p, folder / p.name)
    print(f"{name:10s} train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}")

print("Dataset ready in", OUT)