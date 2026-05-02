import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import pickle
import os

def create_synthetic_data(num_samples=1000):
    np.random.seed(42)
    # Features: State_Name, Crop_Type, Crop, N, P, K, pH, rainfall, temperature, Area_in_hectares
    # For simplicity, we'll use numeric dummy encoding for categories or just drop them and use numerical
    N = np.random.randint(0, 140, num_samples)
    P = np.random.randint(5, 145, num_samples)
    K = np.random.randint(5, 205, num_samples)
    temp = np.random.uniform(8.0, 45.0, num_samples)
    rainfall = np.random.uniform(20.0, 298.0, num_samples)
    area = np.random.uniform(1.0, 100.0, num_samples)
    
    # Target: Yield (tons per hectare)
    yield_target = (N * 0.1) + (P * 0.05) + (K * 0.05) + (rainfall * 0.02) + np.random.normal(0, 5, num_samples)
    yield_target = np.clip(yield_target, a_min=0.5, a_max=None)
    
    df = pd.DataFrame({
        'N': N, 'P': P, 'K': K, 'temperature': temp, 'rainfall': rainfall, 'area': area, 'yield': yield_target
    })
    return df

def train_and_save():
    print("Generating synthetic data for yield prediction...")
    df = create_synthetic_data(1000)
    X = df.drop('yield', axis=1)
    y = df['yield']
    
    print("Training Random Forest Regressor...")
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X, y)
    
    os.makedirs('../backend/ml_models', exist_ok=True)
    model_path = '../backend/ml_models/yield_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(reg, f)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save()
