import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

# Disease configurations
DISEASES = {
    'diabetes': {
        'file': 'dataset/diabetes.csv',
        'columns': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'],
        'target': 'Outcome'
    },
    'heart': {
        'file': 'dataset/heart.csv',
        'columns': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'],
        'target': 'target'
    },
    'parkinsons': {
        'file': 'dataset/parkinsons.csv',
        'columns': ['MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE'],
        'target': 'status'
    },
    'liver': {
        'file': 'dataset/liver.csv',
        'columns': ['Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin', 'Alkaline_Phosphotase', 'Alamine_Aminotransferase', 'Aspartate_Aminotransferase', 'Total_Protiens', 'Albumin', 'Albumin_and_Globulin_Ratio'],
        'target': 'Dataset'
    },
    'kidney': {
        'file': 'dataset/kidney.csv',
        'columns': ['age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane'],
        'target': 'classification'
    }
}

def generate_synthetic_data(disease):
    """Generate synthetic dataset for a disease"""
    config = DISEASES[disease]
    np.random.seed(42)
    data = {}
    if disease == 'diabetes':
        data = {
            'Pregnancies': np.random.randint(0, 17, 1000),
            'Glucose': np.random.randint(70, 200, 1000),
            'BloodPressure': np.random.randint(60, 140, 1000),
            'SkinThickness': np.random.randint(0, 100, 1000),
            'Insulin': np.random.randint(0, 850, 1000),
            'BMI': np.random.uniform(18, 50, 1000),
            'DiabetesPedigreeFunction': np.random.uniform(0.08, 2.5, 1000),
            'Age': np.random.randint(21, 81, 1000),
            'Outcome': np.random.randint(0, 2, 1000)
        }
    elif disease == 'heart':
        data = {
            'age': np.random.randint(29, 78, 1000),
            'sex': np.random.randint(0, 2, 1000),
            'cp': np.random.randint(0, 4, 1000),
            'trestbps': np.random.randint(94, 201, 1000),
            'chol': np.random.randint(126, 565, 1000),
            'fbs': np.random.randint(0, 2, 1000),
            'restecg': np.random.randint(0, 3, 1000),
            'thalach': np.random.randint(71, 203, 1000),
            'exang': np.random.randint(0, 2, 1000),
            'oldpeak': np.random.uniform(0, 6.2, 1000),
            'slope': np.random.randint(0, 3, 1000),
            'ca': np.random.randint(0, 5, 1000),
            'thal': np.random.randint(0, 4, 1000),
            'target': np.random.randint(0, 2, 1000)
        }
    elif disease == 'parkinsons':
        data = {
            'MDVP:Fo(Hz)': np.random.uniform(88, 261, 1000),
            'MDVP:Fhi(Hz)': np.random.uniform(102, 592, 1000),
            'MDVP:Flo(Hz)': np.random.uniform(65, 239, 1000),
            'MDVP:Jitter(%)': np.random.uniform(0.001, 0.034, 1000),
            'MDVP:Jitter(Abs)': np.random.uniform(0.000007, 0.00026, 1000),
            'MDVP:RAP': np.random.uniform(0.00068, 0.021, 1000),
            'MDVP:PPQ': np.random.uniform(0.00092, 0.02, 1000),
            'Jitter:DDP': np.random.uniform(0.002, 0.064, 1000),
            'MDVP:Shimmer': np.random.uniform(0.009, 0.12, 1000),
            'MDVP:Shimmer(dB)': np.random.uniform(0.085, 1.3, 1000),
            'Shimmer:APQ3': np.random.uniform(0.004, 0.056, 1000),
            'Shimmer:APQ5': np.random.uniform(0.005, 0.079, 1000),
            'MDVP:APQ': np.random.uniform(0.007, 0.137, 1000),
            'Shimmer:DDA': np.random.uniform(0.013, 0.169, 1000),
            'NHR': np.random.uniform(0.00065, 0.314, 1000),
            'HNR': np.random.uniform(8.4, 33.0, 1000),
            'RPDE': np.random.uniform(0.256, 0.685, 1000),
            'DFA': np.random.uniform(0.574, 0.825, 1000),
            'spread1': np.random.uniform(-7.96, -2.43, 1000),
            'spread2': np.random.uniform(0.006, 0.45, 1000),
            'D2': np.random.uniform(1.42, 3.67, 1000),
            'PPE': np.random.uniform(0.044, 0.527, 1000),
            'status': np.random.randint(0, 2, 1000)
        }
    elif disease == 'liver':
        data = {
            'Age': np.random.randint(4, 90, 1000),
            'Gender': np.random.choice([0, 1], 1000),  # 0: Male, 1: Female
            'Total_Bilirubin': np.random.uniform(0.4, 75, 1000),
            'Direct_Bilirubin': np.random.uniform(0.1, 19.7, 1000),
            'Alkaline_Phosphotase': np.random.randint(63, 2110, 1000),
            'Alamine_Aminotransferase': np.random.randint(10, 2000, 1000),
            'Aspartate_Aminotransferase': np.random.randint(10, 4929, 1000),
            'Total_Protiens': np.random.uniform(2.7, 9.6, 1000),
            'Albumin': np.random.uniform(0.9, 5.5, 1000),
            'Albumin_and_Globulin_Ratio': np.random.uniform(0.3, 2.8, 1000),
            'Dataset': np.random.randint(1, 3, 1000)  # 1: No disease, 2: Disease
        }
        # Adjust target to 0/1
        data['Dataset'] = data['Dataset'] - 1
    elif disease == 'kidney':
        data = {
            'age': np.random.randint(2, 90, 1000),
            'bp': np.random.randint(50, 180, 1000),
            'sg': np.random.uniform(1.005, 1.025, 1000),
            'al': np.random.randint(0, 6, 1000),
            'su': np.random.randint(0, 6, 1000),
            'rbc': np.random.randint(0, 2, 1000),
            'pc': np.random.randint(0, 2, 1000),
            'pcc': np.random.randint(0, 2, 1000),
            'ba': np.random.randint(0, 2, 1000),
            'bgr': np.random.randint(22, 490, 1000),
            'bu': np.random.randint(1.5, 391, 1000),
            'sc': np.random.uniform(0.4, 76, 1000),
            'sod': np.random.randint(4.5, 163, 1000),
            'pot': np.random.uniform(2.5, 47, 1000),
            'hemo': np.random.uniform(3.1, 17.8, 1000),
            'pcv': np.random.randint(9, 54, 1000),
            'wc': np.random.randint(2200, 26400, 1000),
            'rc': np.random.uniform(2.1, 8.0, 1000),
            'htn': np.random.randint(0, 2, 1000),
            'dm': np.random.randint(0, 2, 1000),
            'cad': np.random.randint(0, 2, 1000),
            'appet': np.random.randint(0, 2, 1000),
            'pe': np.random.randint(0, 2, 1000),
            'ane': np.random.randint(0, 2, 1000),
            'classification': np.random.randint(0, 2, 1000)
        }
    df = pd.DataFrame(data)
    df.to_csv(config['file'], index=False)
    return df

def load_and_preprocess_data(disease):
    """Load and preprocess data for a disease"""
    config = DISEASES[disease]
    if not os.path.exists(config['file']):
        print(f"Generating synthetic data for {disease}")
        df = generate_synthetic_data(disease)
    else:
        df = pd.read_csv(config['file'])
    
    X = df[config['columns']]
    y = df[config['target']]
    
    # Handle categorical
    if disease == 'liver':
        X = pd.get_dummies(X, columns=['Gender'], drop_first=True)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def get_input_features(disease):
    """Get feature names for input"""
    config = DISEASES[disease]
    features = config['columns']
    if disease == 'liver':
        features = [f for f in features if f != 'Gender'] + ['Gender_1']
    return features