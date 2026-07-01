import time
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import BatchNormalization, Reshape, LSTM
from tensorflow.keras.layers import Dense, Dropout

X = np.load("models/X.npy")
y = np.load("models/y.npy")

X = X[..., np.newaxis]

le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_cat,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

results = []

def evaluate_dl(name, y_true, y_pred, elapsed):

    y_true = np.argmax(y_true, axis=1)
    y_pred = np.argmax(y_pred, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=le.classes_,
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "accuracy": float(accuracy),
        "accuracy_percent": float(accuracy * 100),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "training_time_seconds": float(elapsed)
    }

    joblib.dump(metrics, f"models/{name.lower()}_metrics.pkl")
    np.save(f"models/{name.lower()}_confusion.npy", cm)

    with open(f"models/{name.lower()}_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Precision (%)": round(precision * 100, 2),
        "Recall (%)": round(recall * 100, 2),
        "F1 Score (%)": round(f1 * 100, 2),
        "Training Time (s)": round(elapsed, 2)
    })

    print(f"\n{name} Results")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1 Score : {f1 * 100:.2f}%")
    print(f"Training Time: {elapsed:.2f}s")

model = Sequential()

model.add(Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(40, 128, 1)))
model.add(BatchNormalization())
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling2D((2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling2D((2, 2)))

model.add(Reshape((-1, 128)))
model.add(LSTM(128))

model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(len(le.classes_), activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n==============================")
print("TRAINING CNN + LSTM")
print("==============================")

start = time.time()

model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32,
    verbose=1
)

elapsed = time.time() - start

y_pred = model.predict(X_test)

model.save("models/cnn_lstm.h5")

evaluate_dl(
    "CNN_LSTM",
    y_test,
    y_pred,
    elapsed
)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy (%)",
    ascending=False
)

results_df["Rank"] = range(1, len(results_df) + 1)

results_df.to_csv("models/model_results_dl.csv", index=False)

print("\n==============================")
print("FINAL DL RESULTS")
print("==============================")

print(results_df)