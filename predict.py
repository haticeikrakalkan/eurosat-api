import torch
from PIL import Image
from torchvision import transforms
from model import load_model

class_names = ["AnnualCrop", "Forest", "HerbaceousVegetation",
               "Highway", "Industrial", "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]

eval_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict(model, image):
    image = Image.open(image)
    image = image.convert("RGB")
    image = eval_tf(image)
    image = image.unsqueeze(0)
    with torch.inference_mode():
        logits = model(image)
        probs = logits.softmax(dim=1)[0]
        top_probs, top_idx = probs.topk(3)
    top3 = [
        {"class": class_names[i], "confidence": p}
        for p, i in zip(top_probs.tolist(), top_idx.tolist())
    ]
    return top3[0]["class"], top3[0]["confidence"], top3


if __name__ == "__main__":
    model = load_model("models/resnet18_eurosat_v2.pth")
    print(predict(model, image="image.jpg" ))
