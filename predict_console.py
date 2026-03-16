import numpy as np
from tensorflow.keras.models import load_model
from preprocessing import DISEASES, get_input_features, load_and_preprocess_data
import pandas as pd

def predict_disease(disease, inputs):
    """Predict disease based on inputs"""
    model_path = f"models/{disease}_model.h5"
    model = load_model(model_path)
    
    # Load scaler
    _, _, _, _, scaler = load_and_preprocess_data(disease)
    
    features = get_input_features(disease)
    
    # Prepare input
    input_df = pd.DataFrame([inputs], columns=features)
    input_scaled = scaler.transform(input_df)
    
    prediction = model.predict(input_scaled)[0][0]
    confidence = prediction if prediction > 0.5 else 1 - prediction
    
    return prediction > 0.5, confidence

def main():
    print("Multiple Disease Prediction System")
    print("Available diseases:")
    for i, disease in enumerate(DISEASES.keys(), 1):
        print(f"{i}. {disease.capitalize()}")
    
    try:
        choice = int(input("Select disease (1-5): ")) - 1
        disease = list(DISEASES.keys())[choice]
        
        features = get_input_features(disease)
        print(f"Enter values for {disease}:")
        inputs = []
        for feature in features:
            if feature == 'Gender_1':
                gender = int(input("Gender (0: Male, 1: Female): "))
                inputs.append(1 if gender == 1 else 0)
            else:
                val = float(input(f"{feature}: "))
                inputs.append(val)
        
        has_disease, confidence = predict_disease(disease, inputs)
        
        result = "Positive" if has_disease else "Negative"
        print(f"Prediction: {result} for {disease}")
        print(f"Confidence: {confidence:.2f}")
        
    except (ValueError, IndexError) as e:
        print("Invalid input. Please try again.")
        main()

if __name__ == "__main__":
    main()