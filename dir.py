import streamlit as st
import librosa
import numpy as np
import os
import pickle
import pandas as pd

# ---- Load trained pipeline (Scaler + Logistic Regression) ----
with open("LR.pkl", "rb") as f:
    model = pickle.load(f)

# ---- Feature extraction ----
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)

    # MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfccs_mean = np.mean(mfccs, axis=1)  

    # Pitch
    pitch = librosa.yin(y, fmin=50, fmax=500, sr=sr)
    pitch_mean = np.mean(pitch)

    # ZCR
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = np.mean(zcr)

    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_mean = np.mean(centroid)

    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    rolloff_mean = np.mean(rolloff)

    # Combine features
    features = np.hstack([
        mfccs_mean, pitch_mean, zcr_mean,
        centroid_mean, rolloff_mean
    ])

    return features.reshape(1, -1)

# ---- Streamlit UI ----
st.title("🎤 Parkinson’s Disease Detection (Batch Mode)")

folder = st.text_input("📂 Enter the folder path containing WAV files:")

if folder:
    if not os.path.isdir(folder):
        st.error("❌ Invalid directory path. Please check again.")
    else:
        files = [f for f in os.listdir(folder) if f.endswith(".wav")]

        if len(files) == 0:
            st.warning("⚠️ No .wav files found in this directory.")
        else:
            st.success(f"✅ Found {len(files)} audio files.")
            results = []

            for file in files:
                file_path = os.path.join(folder, file)

                try:
                    features = extract_features(file_path)
                    pred = model.predict(features)[0]
                    #prob = model.predict_proba(features)[0]

                    results.append({
                        "File": file,
                        "Prediction": "Parkinson’s" if pred == 1 else "Healthy",
                        #"Probability_Healthy": round(prob[0], 4),
                        #"Probability_Parkinson’s": round(prob[1], 4)
                    })

                except Exception as e:
                    results.append({
                        "File": file,
                        "Prediction": "Error",
                        "Probability_Healthy": str(e),
                        "Probability_Parkinson’s": "-"
                    })

            # Convert to DataFrame
            df = pd.DataFrame(results)

            # Show results
            st.write("### Results")
            st.dataframe(df, use_container_width=True)

            # Download option
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Results as CSV",
                data=csv,
                file_name="parkinson_predictions.csv",
                mime="text/csv"
            )
