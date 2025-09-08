

---

# 🎵 Music Genre Classification with Deep Learning

This project is a **Streamlit web app** that classifies songs into different genres (e.g., rock, jazz, classical, pop) using **audio features and deep learning models**.

---

## 🚀 Features

* Upload an audio file (`.wav`)
* Convert audio into **log-mel spectrograms**
* Predict genre using:

  * Random Forest (baseline on MFCCs)
  * CNN (trained on spectrograms)
  * Transfer Learning with VGG16
* Interactive **Streamlit UI** to explore predictions

---

## 🛠️ Installation

Clone this repo and install dependencies:

```bash
git clone https://github.com/yourusername/musicgenre.git
cd musicgenre
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the Streamlit app:

```bash
streamlit run app.py
```

Then open the local URL (usually `http://localhost:8501`) in your browser.

---

## 📂 Project Structure

```
music-genre-classification/
│── app.py                # Streamlit app entry point
│── notebook/             # Jupyter notebooks (experiments, training)
│── requirements.txt      # Python dependencies
│── README.md             # Project description
│── models/               # Saved models (CNN, VGG16, etc.)
│── data/                 # Dataset or spectrograms (not in repo if too large)
```

---

## 📊 Models

* **Random Forest** on MFCC features
* **CNN** trained on log-mel spectrograms
* **VGG16 Transfer Learning** for better accuracy

---

## 🌐 Deployment

This app can be deployed easily on:


## 🙌 Acknowledgements

* Dataset: [GTZAN Music Genre Dataset](http://marsyas.info/downloads/datasets.html)
* Libraries: `TensorFlow`, `Keras`, `Librosa`, `Streamlit`

---
