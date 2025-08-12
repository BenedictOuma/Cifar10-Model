import os
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import io
import tensorflow as tf
from keras.models import load_model

model = load_model('Cifar_Model.keras')
app = FastAPI()

# Allow requests from any origin (for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image = image.resize((32, 32))
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
   content = await file.read()
   image_array = preprocess_image(content)
   predictions = model.predict(image_array)
   predicted_class = class_names[np.argmax(predictions[0])]
   return JSONResponse(content={"Class": predicted_class})

@app.get("/")
async def root():
    return {"Message": "Welcome to the CIFAR-10 image classification API. Upload an image to get predictions at /predict/."}