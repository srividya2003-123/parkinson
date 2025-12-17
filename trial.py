import streamlit as st
import librosa
import numpy as np
import pickle


model = pickle.load(open("DT.pkl", "rb"))

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)

    # MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfccs_mean = np.mean(mfccs, axis=1)  # 13 values

    # Pitch (fundamental frequency using librosa.yin)
    pitch = librosa.yin(y, fmin=50, fmax=500, sr=sr)
    pitch_mean = np.mean(pitch)

    # Zero-Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = np.mean(zcr)

    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_mean = np.mean(centroid)

    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    rolloff_mean = np.mean(rolloff)

    # Combine all features into a single vector
    features = np.hstack([mfccs_mean,
                          pitch_mean,
                          zcr_mean,
                          centroid_mean,
                          rolloff_mean])
    return features.reshape(1, -1)  # (1, 18)


st.title("🎤 Parkinson’s Disease Detection from Voice")

uploaded_file = st.file_uploader("Upload a .wav file", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")

    with open("temp.wav", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.write("✅ Extracting features from audio...")
    features = extract_features("temp.wav")

    st.write("Features Extracted:")
    st.write(features)

    # Prediction
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0] if hasattr(model, "predict_proba") else None

    if prediction == 1:
        st.error("🔴 Model Prediction: Parkinson’s Detected")
    else:
        st.success("🟢 Model Prediction: Healthy")

    if prob is not None:
        st.write("Prediction Probabilities:", prob)
