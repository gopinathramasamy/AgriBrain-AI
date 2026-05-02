import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

def create_synthetic_data(num_samples=1000):
    np.random.seed(42)
    # Features: Dummy features representing image properties (e.g., color histograms)
    f1 = np.random.uniform(0, 1, num_samples)
    f2 = np.random.uniform(0, 1, num_samples)
    f3 = np.random.uniform(0, 1, num_samples)
    
    # Target: Disease Label
    diseases = ['Apple Scab', 'Apple Black Rot', 'Cedar Apple Rust', 'Healthy',
                'Corn Gray Leaf Spot', 'Corn Common Rust', 'Corn Northern Leaf Blight',
                'Grape Black Rot', 'Grape Esca', 'Grape Leaf Blight',
                'Potato Early Blight', 'Potato Late Blight', 'Tomato Bacterial Spot',
                'Tomato Early Blight', 'Tomato Late Blight', 'Tomato Leaf Mold']
    label = np.random.choice(diseases, num_samples)
    
    df = pd.DataFrame({'f1': f1, 'f2': f2, 'f3': f3, 'label': label})
    return df

def train_and_save():
    print("Generating synthetic data for disease detection...")
    df = create_synthetic_data(1000)
    X = df.drop('label', axis=1)
    y = df['label']
    
    print("Training Random Forest Classifier (Mock for CNN)...")
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    
    os.makedirs('../backend/ml_models', exist_ok=True)
    model_path = '../backend/ml_models/disease_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save()
