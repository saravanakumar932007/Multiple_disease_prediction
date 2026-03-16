import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from preprocessing import load_and_preprocess_data, DISEASES
import os

def build_model(input_shape):
    """Build the neural network model"""
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_shape,)),
        Dense(32, activation='relu'),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def train_disease_model(disease):
    """Train model for a specific disease"""
    print(f"Training model for {disease}...")
    
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(disease)
    
    model = build_model(X_train.shape[1])
    
    history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), verbose=1)
    
    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"{disease} Model - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
    
    # Save model
    model_path = f"models/{disease}_model.h5"
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    return history

if __name__ == "__main__":
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    for disease in DISEASES.keys():
        train_disease_model(disease)