# Multiple Disease Prediction Using Deep Learning

## Project Description

This project builds a machine learning / deep learning system that predicts multiple diseases based on patient medical parameters using TensorFlow/Keras. It includes predictions for Diabetes, Heart Disease, Parkinson's Disease, Liver Disease, and Kidney Disease.

## Features

- Separate deep learning models for each disease
- Console-based prediction interface
- Streamlit web dashboard
- Data visualization charts
- Synthetic dataset generation

## Installation

1. Clone the repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Generate datasets:
   ```
   python generate_datasets.py
   ```

2. Train the models:
   ```
   python train_models.py
   ```

3. Run console predictor:
   ```
   python predict_console.py
   ```

4. Run Streamlit web app:
   ```
   streamlit run app.py
   ```

## Screenshots

- [Console Prediction](screenshots/console.png)
- [Web Dashboard](screenshots/dashboard.png)
- [Visualization](screenshots/visualization.png)

## Project Structure

- `dataset/`: Contains CSV files for each disease
- `models/`: Trained model files (.h5)
- `preprocessing.py`: Data preprocessing functions
- `train_models.py`: Model training script
- `predict_console.py`: Console prediction interface
- `app.py`: Streamlit web application
- `visualization.py`: Data visualization functions
- `generate_datasets.py`: Script to generate synthetic datasets
- `requirements.txt`: Python dependencies
- `README.md`: Project documentation