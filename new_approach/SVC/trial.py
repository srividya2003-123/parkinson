import streamlit as st
import pickle
import librosa
import numpy as np
import os

# ==== Load Trained SVC Model (Pipeline with Scaler + Model) ====
model_path = "SVC.pkl"   # Change if your file name is different
pipeline = pickle.load(open(model_path, "rb"))

# ==== Feature Extraction Function ====
def extract_features(file_path, n_mfcc=20):
    try:
        audio, sr = librosa.load(file_path, sr=None)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        return np.mean(mfccs.T, axis=0)
    except Exception as e:
        st.error(f"Error processing {file_path}: {e}")
        return None

# ==== Streamlit App ====
st.title("🎙️ Parkinson's Disease Audio Classifier")
st.write("Upload a voice recording to classify as **Parkinson's** or **Healthy**.")

# Upload audio file
uploaded_file = st.file_uploader("Upload a WAV file", type=["wav"])

if uploaded_file is not None:
    # Play uploaded audio
    st.audio(uploaded_file, format="audio/wav")

    # Save uploaded file temporarily
    temp_file = "temp_audio.wav"
    with open(temp_file, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Extract features
    features = extract_features(temp_file)

    if features is not None:
        # Predict
        prediction = pipeline.predict([features])[0]
        label = "🧑‍⚕️ Parkinson's Detected" if prediction == 1 else "✅ Healthy"

        # Show result
        st.subheader("Prediction Result:")
        st.success(label)

    # Remove temp file
    if os.path.exists(temp_file):
        os.remove(temp_file)
