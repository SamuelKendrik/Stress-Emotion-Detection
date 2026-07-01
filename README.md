# Stress Emotion Detection

A machine learning and deep learning project for detecting human stress/emotion from speech audio.

## Features

* Audio preprocessing and feature extraction
* Machine Learning model training
* CNN + LSTM Deep Learning model
* Streamlit web application for inference
* Pre-trained models included

---

## Project Structure

```text
speech-emotion-project/
│
├── dl/
│   └── train_cnn_lstm.py
├── features/
│   └── preprocess.py
├── ml/
│   ├── build_dataset.py
│   └── train_ml.py
├── models/
├── app.py
├── requirements.txt
└── README.md
```

---

## Requirements

* Python 3.11 (recommended)
* pip

All required Python packages are listed in `requirements.txt`.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/SamuelKendrik/Stress-Emotion-Detection.git
cd Stress-Emotion-Detection
```

Create a virtual environment (recommended):

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

After the server starts, open the URL shown in your terminal (usually `http://localhost:8501`).

---

## Training the Models

### Machine Learning Models

```bash
python ml/train_ml.py
```

### CNN + LSTM Model

```bash
python dl/train_cnn_lstm.py
```

---

## Models

This repository includes pre-trained models located in the `models/` directory.

You can use the application directly without retraining.

---

## Dataset

The dataset is **not included** in this repository due to its size.

If you want to retrain the models, place your dataset inside:

```text
dataset/
```

---

## Technologies Used

* Python
* TensorFlow / Keras
* Scikit-learn
* NumPy
* Librosa
* Streamlit
* XGBoost

---

## Notes

* Ensure all dependencies are installed before running the project.
* If you train new models, replace or save them inside the `models/` directory.
* The application expects the trained models to remain in the `models/` folder.

---

## License

This project is intended for educational and research purposes.
