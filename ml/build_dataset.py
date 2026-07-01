import os
import sys
import numpy as np

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from features.preprocess import extract_features, get_label

DATASET_PATH = "dataset"

X = []
y = []

print("Building dataset...")

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:

        if not file.endswith(".wav"):
            continue

        file_path = os.path.join(root, file)

        try:
            features = extract_features(file_path)

            if features.shape != (40, 128):
                continue

            X.append(features)
            y.append(get_label(file))

        except Exception:
            continue

X = np.array(X)
y = np.array(y)

os.makedirs("models", exist_ok=True)

np.save("models/X.npy", X)
np.save("models/y.npy", y)

print("Dataset Built Successfully!")
print("X Shape:", X.shape)
print("y Shape:", y.shape)