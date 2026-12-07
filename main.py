from fastapi import FastAPI, File, UploadFile
from model import load_model
from predict import predict

app = FastAPI()
model = load_model("models/resnet18_eurosat_v2.pth")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict_image(file: UploadFile = File(...)):
    class_name, confidence = predict(model, file.file)
    return {"class":class_name, "confidence": confidence}