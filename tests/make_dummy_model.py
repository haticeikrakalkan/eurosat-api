import torch
from torch import nn
import torchvision.models as models
import os

model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Linear(512, 10))
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/dummy_model.pth")