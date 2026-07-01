import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)

print("Loading dataset...")

X = np.load("models/X.npy")
y = np.load("models/y.npy")

print("X Shape:", X.shape)
print("y Shape:", y.shape)

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_ml = X.reshape(
    X.shape[0],
    -1
)

print("ML Shape:", X_ml.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X_ml,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

results = []


def evaluate_model(name, y_true, y_pred, elapsed):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=le.classes_,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    metrics = {
        "accuracy": float(accuracy),
        "accuracy_percent": float(accuracy * 100),

        "precision": float(precision),
        "precision_percent": float(precision * 100),

        "recall": float(recall),
        "recall_percent": float(recall * 100),

        "f1_score": float(f1),
        "f1_score_percent": float(f1 * 100),

        "training_time_seconds": float(elapsed)
    }

    joblib.dump(
        metrics,
        f"models/{name.lower()}_metrics.pkl"
    )

    np.save(
        f"models/{name.lower()}_confusion.npy",
        cm
    )

    with open(
        f"models/{name.lower()}_report.txt",
        "w",
        encoding="utf-8"
    ) as f:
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


print("\n==============================")
print("TRAINING RANDOM FOREST")
print("==============================")

start = time.time()

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    verbose=2
)

rf.fit(
    X_train,
    y_train
)

elapsed = time.time() - start

rf_pred = rf.predict(
    X_test
)

joblib.dump(
    rf,
    "models/random_forest.pkl"
)

evaluate_model(
    "Random_Forest",
    y_test,
    rf_pred,
    elapsed
)

print("\n==============================")
print("TRAINING XGBOOST")
print("==============================")

start = time.time()

num_classes = len(le.classes_)

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    objective="multi:softprob",
    num_class=num_classes,
    eval_metric="mlogloss",
    random_state=42
)

xgb.fit(
    X_train,
    y_train,
    eval_set=[(X_test, y_test)],
    verbose=True
)

elapsed = time.time() - start

xgb_pred = np.argmax(
    xgb.predict_proba(X_test),
    axis=1
)

joblib.dump(
    xgb,
    "models/xgboost.pkl"
)

evaluate_model(
    "XGBoost",
    y_test,
    xgb_pred,
    elapsed
)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy (%)",
    ascending=False
)

results_df["Rank"] = range(
    1,
    len(results_df) + 1
)

results_df.to_csv(
    "models/model_results_ml.csv",
    index=False
)

joblib.dump(
    le,
    "models/label_encoder.pkl"
)

np.save(
    "models/class_names.npy",
    le.classes_
)

print("\n==============================")
print("FINAL RESULTS")
print("==============================")

print(results_df)

print("\nSaved:")
print("✓ random_forest.pkl")
print("✓ xgboost.pkl")
print("✓ label_encoder.pkl")
print("✓ class_names.npy")
print("✓ model_results_ml.csv")