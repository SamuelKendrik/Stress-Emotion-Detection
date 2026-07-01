import streamlit as st
import numpy as np
import librosa
import joblib
import tensorflow as tf
import tempfile
import os
import matplotlib.pyplot as plt

# ================= CONFIG =================
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

plt.style.use("dark_background")

emotion_labels = [
    "neutral", "calm", "happy", "sad",
    "angry", "fearful", "disgust", "surprised"
]

# ================= LOAD MODELS =================
@st.cache_resource
def load_models():
    try:
        rf = joblib.load("models/random_forest.pkl")
        xgb = joblib.load("models/xgboost.pkl")
        le = joblib.load("models/label_encoder.pkl")

        cnn = tf.keras.models.load_model("models/cnn_lstm.h5")

        rf_metrics = joblib.load("models/random_forest_metrics.pkl")
        xgb_metrics = joblib.load("models/xgboost_metrics.pkl")
        cnn_metrics = joblib.load("models/cnn_lstm_metrics.pkl")

        rf_cm = np.load("models/random_forest_confusion.npy")
        xgb_cm = np.load("models/xgboost_confusion.npy")
        cnn_cm = np.load("models/cnn_lstm_confusion.npy")

        class_names = np.load("models/class_names.npy", allow_pickle=True)

        return rf, xgb, le, cnn, rf_metrics, xgb_metrics, cnn_metrics, rf_cm, xgb_cm, cnn_cm, class_names

    except Exception as e:
        st.error(f"Model loading error: {e}")
        return [None] * 11

(
    rf_model,
    xgb_model,
    label_encoder,
    cnn_model,
    rf_metrics,
    xgb_metrics,
    cnn_metrics,
    rf_cm,
    xgb_cm,
    cnn_cm,
    class_names
) = load_models()

# ================= AUDIO =================
def extract_cnn_input(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

    if mfcc.shape[1] < 128:
        pad_width = 128 - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)))
    else:
        mfcc = mfcc[:, :128]

    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)

    return mfcc.reshape(1, 40, 128, 1)

def save_audio(file):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.write(file.getbuffer())
    tmp.close()
    return tmp.name

def load_audio(file):
    path = save_audio(file)
    audio, sr = librosa.load(path, sr=22050)
    os.unlink(path)
    return audio, sr

def extract_ml_input(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

    if mfcc.shape[1] < 128:
        mfcc = np.pad(mfcc, ((0, 0), (0, 128 - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :128]

    return mfcc.reshape(1, -1)   # flatten → 5120

def extract_mel(audio, sr):
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    mel = librosa.power_to_db(mel, ref=np.max)

    if mel.shape[1] < 87:
        mel = np.pad(mel, ((0, 0), (0, 87 - mel.shape[1])))
    else:
        mel = mel[:, :87]

    mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-8)
    return mel.reshape(1, 128, 87, 1)

# ================= UI =================
st.title("🎧 Speech Emotion Recognition System")
st.divider()

page = st.segmented_control(
    "Navigation",
    ["🏠 Home", "📉 Confusion Matrix", "📊 Model Comparison", "ℹ About"],
    default="🏠 Home",
    label_visibility="collapsed"
)

# ================= HOME =================
if page == "🏠 Home":

    file = st.file_uploader("Upload WAV file", type=["wav"])

    if file:

        st.audio(file)

        audio, sr = load_audio(file)

        mfcc = extract_ml_input(audio, sr)
        mel = extract_mel(audio, sr)

        # ================= RF =================
        rf_pred = rf_model.predict(mfcc)[0]
        rf_emotion = class_names[rf_pred]
        rf_prob = np.max(rf_model.predict_proba(mfcc)) * 100

        # ================= XGB =================
        xgb_pred = xgb_model.predict(mfcc)[0]
        xgb_emotion = class_names[xgb_pred]
        xgb_prob = np.max(xgb_model.predict_proba(mfcc)) * 100

        # ================= CNN =================
        cnn_input = extract_cnn_input(audio, sr)
        cnn_pred = cnn_model.predict(cnn_input, verbose=0)
        cnn_emotion = class_names[np.argmax(cnn_pred)]
        cnn_prob = np.max(cnn_pred) * 100

        # ================= DISPLAY =================
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Random Forest", rf_emotion, f"{rf_prob:.2f}%")

        with col2:
            st.metric("XGBoost", xgb_emotion, f"{xgb_prob:.2f}%")

        with col3:
            st.metric("CNN-LSTM", cnn_emotion, f"{cnn_prob:.2f}%")

        # ================= BAR =================
        fig, ax = plt.subplots()

        ax.bar(
            ["RF", "XGBoost", "CNN"],
            [rf_prob, xgb_prob, cnn_prob]
        )

        ax.set_ylim(0, 100)

        st.pyplot(fig)

# ================= CONFUSION MATRIX =================
elif page == "📉 Confusion Matrix":

    st.subheader("Confusion Matrix Comparison")

    col1, col2, col3 = st.columns(3)

    def plot_cm(cm, title):
        fig, ax = plt.subplots(figsize=(3.2, 3.2))

        im = ax.imshow(cm, cmap="Blues")

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("True", fontsize=8)

        ax.tick_params(axis='both', which='major', labelsize=6)

        # ================= ADD NUMBERS =================
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=6
                )

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        return fig

    with col1:
        st.markdown("### 🌲 Random Forest")
        st.pyplot(plot_cm(rf_cm, "Random Forest"))

    with col2:
        st.markdown("### ⚡ XGBoost")
        st.pyplot(plot_cm(xgb_cm, "XGBoost"))

    with col3:
        st.markdown("### 🧠 CNN-LSTM")
        st.pyplot(plot_cm(cnn_cm, "CNN-LSTM"))

# ================= MODEL COMPARISON =================
elif page == "📊 Model Comparison":

    st.subheader("Model Performance")

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

    rf_vals = [
        rf_metrics["accuracy"] * 100,
        rf_metrics["precision"] * 100,
        rf_metrics["recall"] * 100,
        rf_metrics["f1_score"] * 100
    ]

    xgb_vals = [
        xgb_metrics["accuracy"] * 100,
        xgb_metrics["precision"] * 100,
        xgb_metrics["recall"] * 100,
        xgb_metrics["f1_score"] * 100
    ]

    cnn_vals = [
        cnn_metrics["accuracy"] * 100,
        cnn_metrics["precision"] * 100,
        cnn_metrics["recall"] * 100,
        cnn_metrics["f1_score"] * 100
    ]

    x = np.arange(len(metrics))

    fig, ax = plt.subplots()

    ax.bar(x - 0.25, rf_vals, width=0.25, label="Random Forest")
    ax.bar(x, xgb_vals, width=0.25, label="XGBoost")
    ax.bar(x + 0.25, cnn_vals, width=0.25, label="CNN-LSTM")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 100)
    ax.legend()

    st.pyplot(fig)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Random Forest Accuracy", f"{rf_metrics['accuracy']*100:.2f}%")

    with col2:
        st.metric("XGBoost Accuracy", f"{xgb_metrics['accuracy']*100:.2f}%")

    with col3:
        st.metric("CNN Accuracy", f"{cnn_metrics['accuracy']*100:.2f}%")

# ================= ABOUT =================
elif page == "ℹ About":

    st.markdown("""
### Speech Emotion Recognition System

Models:
- 🌲 Random Forest
- ⚡ XGBoost
- 🧠 CNN + LSTM

Dataset:
RAVDESS (1440 audio samples)

Features:
- MFCC (ML models)
- Mel Spectrogram (DL model)

Emotions:
neutral, calm, happy, sad, angry, fearful, disgust, surprised
""")