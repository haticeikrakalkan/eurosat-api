from fastapi import FastAPI, File, UploadFile
from model import load_model
from predict import predict
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi import HTTPException
from PIL import UnidentifiedImageError
import os

app = FastAPI()
model_path = os.environ.get("MODEL_PATH", "models/resnet18_eurosat_v2.pth")
model = load_model(model_path)
BASE_DIR = Path(__file__).parent

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict_image(file: UploadFile = File(...)):
    try:
        class_name, confidence, top3 = predict(model, file.file)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    return {"class": class_name, "confidence": confidence, "top3": top3}

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")