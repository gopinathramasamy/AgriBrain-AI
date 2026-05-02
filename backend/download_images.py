import os
import requests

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

def download_all():
    images_dir = os.path.join(os.path.dirname(__file__), 'images')
    os.makedirs(images_dir, exist_ok=True)
    
    for crop, url in CROP_IMAGES.items():
        file_path = os.path.join(images_dir, f"{crop}.jpg")
        if os.path.exists(file_path):
            print(f"Skipping {crop}, already exists.")
            continue
            
        print(f"Downloading {crop}...")
        try:
            response = requests.get(url, stream=True, timeout=10)
            if response.status_code == 200:
                with open(file_path, 'wb') as f:
                    for chunk in response.iter_content(1024):
                        f.write(chunk)
                print(f"Saved {crop}.jpg")
            else:
                print(f"Failed to download {crop}. Status: {response.status_code}")
        except Exception as e:
            print(f"Error downloading {crop}: {e}")

if __name__ == "__main__":
    download_all()
