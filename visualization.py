import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from preprocessing import DISEASES

def plot_disease_distribution(disease):
    """Plot disease distribution"""
    config = DISEASES[disease]
    df = pd.read_csv(config['file'])
    plt.figure(figsize=(6, 4))
    df[config['target']].value_counts().plot(kind='bar')
    plt.title(f"{disease.capitalize()} Disease Distribution")
    plt.xlabel("Disease Presence")
    plt.ylabel("Count")
    plt.show()

def plot_correlation_heatmap(disease):
    """Plot feature correlation heatmap"""
    config = DISEASES[disease]
    df = pd.read_csv(config['file'])
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.title(f"{disease.capitalize()} Feature Correlation")
    plt.show()

def plot_training_history(history, disease):
    """Plot training accuracy and loss"""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title(f"{disease.capitalize()} Model Accuracy")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f"{disease.capitalize()} Model Loss")
    plt.legend()
    
    plt.show()

if __name__ == "__main__":
    # Example usage
    for disease in DISEASES.keys():
        plot_disease_distribution(disease)
        plot_correlation_heatmap(disease)
        # For history, need to load from training, but for demo, skip