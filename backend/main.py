from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np
import os
import random
import json

app = FastAPI(title="AgriBrain API")

# Configure CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Base path for models
MODELS_DIR = os.path.join(os.path.dirname(__file__), "ml_models")

def load_model(filename):
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return None

# Load models if available
crop_model = load_model('crop_model.pkl')
yield_model = load_model('yield_model.pkl')
fertilizer_model = load_model('fertilizer_model.pkl')
disease_model = load_model('disease_model.pkl')

def load_json(filename):
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

crop_profiles = load_json('crop_profiles.json')
crop_classes = load_json('crop_classes.json')

CROP_IMAGES = {
    'rice': 'https://images.unsplash.com/photo-1586201375761-83865001e31c?auto=format&fit=crop&q=80&w=500',
    'maize': 'https://images.unsplash.com/photo-1551754655-cd27e38d2076?auto=format&fit=crop&q=80&w=500',
    'chickpea': 'https://images.unsplash.com/photo-1515589654514-61c0e3521db3?auto=format&fit=crop&q=80&w=500',
    'kidneybeans': 'https://images.unsplash.com/photo-1551462147-19a9a3b6ce12?auto=format&fit=crop&q=80&w=500',
    'pigeonpeas': 'https://images.unsplash.com/photo-1515589654514-61c0e3521db3?auto=format&fit=crop&q=80&w=500',
    'mothbeans': 'https://images.unsplash.com/photo-1596040033229-a9821ebd058d?auto=format&fit=crop&q=80&w=500',
    'mungbean': 'https://images.unsplash.com/photo-1536640712-4d4c36ef0e52?auto=format&fit=crop&q=80&w=500',
    'blackgram': 'https://images.unsplash.com/photo-1613506161491-0da55b7bd994?auto=format&fit=crop&q=80&w=500',
    'lentil': 'https://images.unsplash.com/photo-1589139591410-d021c385c49b?auto=format&fit=crop&q=80&w=500',
    'pomegranate': 'https://images.unsplash.com/photo-1614707662580-b2611a37c9fb?auto=format&fit=crop&q=80&w=500',
    'banana': 'https://images.unsplash.com/photo-1571508601891-ca5e7a713859?auto=format&fit=crop&q=80&w=500',
    'mango': 'https://images.unsplash.com/photo-1553279768-865429fa0078?auto=format&fit=crop&q=80&w=500',
    'grapes': 'https://images.unsplash.com/photo-1537640538966-79f369143f8f?auto=format&fit=crop&q=80&w=500',
    'watermelon': 'https://images.unsplash.com/photo-1587049352847-81a56d773c1c?auto=format&fit=crop&q=80&w=500',
    'muskmelon': 'https://images.unsplash.com/photo-1598512140409-77c8e9d5ab85?auto=format&fit=crop&q=80&w=500',
    'apple': 'https://images.unsplash.com/photo-1560806887-1e4cd0b6bcc6?auto=format&fit=crop&q=80&w=500',
    'orange': 'https://images.unsplash.com/photo-1582979512210-99b6a53386f9?auto=format&fit=crop&q=80&w=500',
    'papaya': 'https://images.unsplash.com/photo-1617112848923-cc2234394a8a?auto=format&fit=crop&q=80&w=500',
    'coconut': 'https://images.unsplash.com/photo-1588725809772-7df7f73a5a8f?auto=format&fit=crop&q=80&w=500',
    'cotton': 'https://images.unsplash.com/photo-1590483868285-d72b22ce0495?auto=format&fit=crop&q=80&w=500',
    'jute': 'https://images.unsplash.com/photo-1558292864-7d52a22c5378?auto=format&fit=crop&q=80&w=500',
    'coffee': 'https://images.unsplash.com/photo-1559525839-b184a4d698c7?auto=format&fit=crop&q=80&w=500'
}

def generate_explanation(crop, req):
    if not crop_profiles or crop not in crop_profiles:
        return f"{crop.capitalize()} is highly recommended based on your soil and weather patterns."
    
    prof = crop_profiles[crop]
    reasons = []
    if abs(req.N - prof['N']) < 20:
        reasons.append(f"Nitrogen levels closely match its ideal requirement ({round(prof['N'])}).")
    if abs(req.temperature - prof['temperature']) < 5:
        reasons.append(f"The temperature is perfect for its growth.")
    if abs(req.rainfall - prof['rainfall']) < 40:
        reasons.append(f"Expected rainfall suits its hydration needs.")
    
    if not reasons:
        return f"Overall soil composition and climate parameters form a good environment for {crop.capitalize()}."
    
    return " ".join(reasons)

class CropRequest(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

class YieldRequest(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    rainfall: float
    area: float

class FertilizerRequest(BaseModel):
    temperature: float
    humidity: float
    moisture: float
    N: float
    K: float
    P: float

@app.get("/")
def read_root():
    return {"message": "Welcome to AgriBrain API"}

@app.post("/api/predict/crop")
def predict_crop(req: CropRequest):
    if not crop_model or not crop_classes:
        return {"recommendations": [{"crop": "rice", "probability": 0.9, "explanation": "Mock explanation", "image": CROP_IMAGES.get("rice")}]}
    
    features = np.array([[req.N, req.P, req.K, req.temperature, req.humidity, req.ph, req.rainfall]])
    probs = crop_model.predict_proba(features)[0]
    
    # Get top 3 indices
    top3_indices = probs.argsort()[-3:][::-1]
    
    recommendations = []
    for idx in top3_indices:
        crop_name = crop_classes[idx]
        prob = float(probs[idx])
        explanation = generate_explanation(crop_name, req)
        image = CROP_IMAGES.get(crop_name, "https://images.unsplash.com/photo-1586201375761-83865001e31c?auto=format&fit=crop&q=80&w=500")
        
        recommendations.append({
            "crop": crop_name,
            "probability": prob,
            "explanation": explanation,
            "image": image
        })
        
    return {"recommendations": recommendations}

@app.post("/api/predict/yield")
def predict_yield(req: YieldRequest):
    if not yield_model:
        return {"predicted_yield": round(random.uniform(1.0, 10.0), 2)}
    
    features = np.array([[req.N, req.P, req.K, req.temperature, req.rainfall, req.area]])
    prediction = yield_model.predict(features)[0]
    return {"predicted_yield": round(prediction, 2)}

@app.post("/api/predict/fertilizer")
def predict_fertilizer(req: FertilizerRequest):
    if not fertilizer_model:
        return {"recommendation": random.choice(['Urea', 'DAP', '14-35-14', '20-20'])}
    
    features = np.array([[req.temperature, req.humidity, req.moisture, req.N, req.K, req.P]])
    prediction = fertilizer_model.predict(features)[0]
    return {"recommendation": prediction}

@app.post("/api/predict/disease")
def predict_disease():
    # In a real app, we would accept a file upload (UploadFile)
    # Since this is a mock implementation for the initial plan:
    diseases = ['Apple Scab', 'Healthy', 'Corn Common Rust', 'Potato Early Blight']
    return {"disease": random.choice(diseases), "confidence": round(random.uniform(0.75, 0.99), 2)}

@app.get("/api/weather")
def get_weather(lat: float = 0.0, lon: float = 0.0):
    # Mocking weather since no API key is provided
    return {
        "temperature": round(random.uniform(20.0, 35.0), 1),
        "humidity": round(random.uniform(40.0, 80.0), 1),
        "condition": random.choice(["Sunny", "Cloudy", "Rainy", "Clear"]),
        "location": f"Lat: {lat}, Lon: {lon}"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
