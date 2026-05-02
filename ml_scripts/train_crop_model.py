import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle
import json
import os

def train_and_save():
    csv_path = 'Crop_recommendation.csv'
    if not os.path.exists(csv_path):
        print(f"Error: Could not find {csv_path}")
        return

    print("Loading real dataset...")
    df = pd.read_csv(csv_path)
    
    # Calculate crop profiles (average feature values for each crop)
    # This will be used by the backend to explain the recommendations
    print("Generating crop profiles...")
    features_list = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    crop_profiles = {}
    for crop in df['label'].unique():
        crop_data = df[df['label'] == crop]
        profile = crop_data[features_list].mean().to_dict()
        crop_profiles[str(crop)] = profile
    
    os.makedirs('backend/ml_models', exist_ok=True)
    profiles_path = 'backend/ml_models/crop_profiles.json'
    with open(profiles_path, 'w') as f:
        json.dump(crop_profiles, f, indent=4)
    print(f"Crop profiles saved to {profiles_path}")

    X = df.drop('label', axis=1)
    y = df['label']
    
    print("Training Random Forest Classifier on real data...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    
    model_path = 'backend/ml_models/crop_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {model_path}")
    
    # Save the class classes_ so backend knows the exact order for predict_proba
    classes_path = 'backend/ml_models/crop_classes.json'
    with open(classes_path, 'w') as f:
        json.dump(clf.classes_.tolist(), f)
    print(f"Classes saved to {classes_path}")

if __name__ == "__main__":
    train_and_save()
