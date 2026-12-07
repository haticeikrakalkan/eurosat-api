import torch
from torch import nn
import torchvision.models as models

def load_model(path):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Linear(512, 10))
    state_dict = torch.load(path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


if __name__ == "__main__":
    model = load_model("models/resnet18_eurosat_v2.pth")
    print(model.fc)
