import numpy as np
import joblib
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.metrics.pairwise import cosine_similarity
import uvicorn
import tempfile
import os

app = FastAPI(title="Women Clothing Visual Search API")

# ---------------------------
# Load pretrained feature extractor and dataset embeddings
# ---------------------------
model = ResNet50(weights="imagenet", include_top=False, pooling="avg")

# Load precomputed dataset embeddings and filenames
embeddings = joblib.load("embeddings.pkl")   # shape: (N, 2048)
filenames = joblib.load("filenames.pkl")     # list of image file paths

# ---------------------------
# Function to extract features from uploaded image
# ---------------------------
def extract_features(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    preprocessed_img = preprocess_input(img_array)
    features = model.predict(preprocessed_img)
    return features.flatten()

# ---------------------------
# Route: Upload image → return top 5 similar images
# ---------------------------
@app.post("/search/")
async def search_similar(file: UploadFile = File("check.jpg")):
    # Save the uploaded image temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # Extract features for the uploaded image
    query_features = extract_features(tmp_path, model)

    # Compute cosine similarity
    similarity = cosine_similarity([query_features], embeddings)[0]
    top_indices = np.argsort(similarity)[-5:][::-1]  # Top 5 similar indices

    # Get top 5 similar image paths
    similar_images = [filenames[i] for i in top_indices]

    # Delete temporary file
    os.remove(tmp_path)

    return JSONResponse(content={"similar_images": similar_images})

# ---------------------------
# Root route
# ---------------------------
@app.get("/")
def home():
    return {"message": "Welcome to the Women Clothing Visual Search API"}

# ---------------------------
# Run the server
# ---------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
