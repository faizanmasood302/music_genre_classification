import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.utils import load_img, img_to_array
import pickle
import json
import os

# -----------------------
# Load Models
# -----------------------
rf_model = pickle.load(open("../Models/rf_model.pkl", "rb"))
scaler = pickle.load(open("../Models/scaler.pkl", "rb"))
encoder = pickle.load(open("../Models/label_encoder.pkl", "rb"))

cnn_model = tf.keras.models.load_model("../Models/cnn_model.h5")
vgg16_model = tf.keras.models.load_model("../Models/vgg16_model.h5")


with open("../Models/class_indices.json", "r") as f:
    class_indices = json.load(f)

inv_class_indices = {v: k for k, v in class_indices.items()}

# -----------------------
# Feature Extraction (RF)
# -----------------------
def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=30)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
    return np.hstack([mfcc, chroma, mel])

# -----------------------
# Spectrogram for CNN/VGG16
# -----------------------
def audio_to_spectrogram(file_path, save_path="temp.png"):
    y, sr = librosa.load(file_path, duration=30)
    S = librosa.feature.melspectrogram(y=y, sr=sr)
    S_DB = librosa.power_to_db(S, ref=np.max)

    plt.figure(figsize=(3,3))
    librosa.display.specshow(S_DB, sr=sr, cmap="viridis")
    plt.axis("off")
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close()

    return save_path

def predict_with_cnn(model, file_path, img_size=(224,224)):
    img_path = audio_to_spectrogram(file_path, "temp.png")

    img = load_img(img_path, target_size=img_size)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    predicted_class = np.argmax(pred, axis=1)[0]
    return inv_class_indices[predicted_class]

# -----------------------
# Streamlit App
# -----------------------
st.title("🎵 Music Genre Classification App")
st.write("Upload an audio file and get predictions from Random Forest, CNN, and VGG16 models.")

uploaded_file = st.file_uploader("Upload Audio", type=["wav", "mp3", "au"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    with open("temp_audio.wav", "wb") as f:
        f.write(uploaded_file.read())

    st.audio("temp_audio.wav")

    # Random Forest Prediction
    features = extract_features("temp_audio.wav")
    features_scaled = scaler.transform([features])
    rf_pred = rf_model.predict(features_scaled)[0]
    rf_genre = encoder.inverse_transform([rf_pred])[0]

    # CNN Prediction
    cnn_genre = predict_with_cnn(cnn_model, "temp_audio.wav")

    # VGG16 Prediction
    vgg16_genre = predict_with_cnn(vgg16_model, "temp_audio.wav")

    # Show Results
    st.subheader("🎶 Predictions")
    st.success(f"Random Forest (MFCC): {rf_genre}")
    st.info(f"CNN (Spectrogram): {cnn_genre}")
    st.warning(f"VGG16 (Spectrogram): {vgg16_genre}")
