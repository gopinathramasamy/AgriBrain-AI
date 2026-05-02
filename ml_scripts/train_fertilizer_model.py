import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

def create_synthetic_data(num_samples=1000):
    np.random.seed(42)
    # Features: Temperature, Humidity, Moisture, Soil Type, Crop Type, Nitrogen, Potassium, Phosphorous
    temp = np.random.uniform(20.0, 40.0, num_samples)
    humidity = np.random.uniform(30.0, 80.0, num_samples)
    moisture = np.random.uniform(20.0, 60.0, num_samples)
    N = np.random.randint(0, 50, num_samples)
    K = np.random.randint(0, 50, num_samples)
    P = np.random.randint(0, 50, num_samples)
    
    # Target: Fertilizer Name
    fertilizers = ['Urea', 'DAP', '14-35-14', '28-28', '17-17-17', '20-20', '10-26-26']
    label = np.random.choice(fertilizers, num_samples)
    
    df = pd.DataFrame({
        'temperature': temp, 'humidity': humidity, 'moisture': moisture,
        'N': N, 'K': K, 'P': P, 'label': label
    })
    return df

def train_and_save():
    print("Generating synthetic data for fertilizer recommendation...")
    df = create_synthetic_data(1000)
    X = df.drop('label', axis=1)
    y = df['label']
    
    print("Training Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    
    os.makedirs('../backend/ml_models', exist_ok=True)
    model_path = '../backend/ml_models/fertilizer_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save()
