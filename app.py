import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from preprocessing import DISEASES, get_input_features, load_and_preprocess_data
import pandas as pd

st.title("Multiple Disease Prediction System")
# Sidebar
disease = st.sidebar.selectbox("Select Disease", list(DISEASES.keys()))

st.header(f"{disease.capitalize()} Disease Prediction")

# Get features
features = get_input_features(disease)

# Input fields
inputs = {}
for feature in features:
    if feature == 'Gender_1':
        inputs[feature] = st.selectbox("Gender", [0, 1], format_func=lambda x: "Female" if x else "Male")
    else:
        inputs[feature] = st.number_input(feature, value=0.0)

# Predict button
if st.button("Predict"):
    # Load model and scaler
    model = load_model(f"models/{disease}_model.h5")
    _, _, _, _, scaler = load_and_preprocess_data(disease)
    
    input_df = pd.DataFrame([list(inputs.values())], columns=features)
    input_scaled = scaler.transform(input_df)
    
    prediction = model.predict(input_scaled)[0][0]
    has_disease = prediction > 0.5
    confidence = max(prediction, 1 - prediction)
    
    result = "Positive" if has_disease else "Negative"
    st.success(f"Prediction: {result}")
    st.info(f"Confidence: {confidence:.2f}")