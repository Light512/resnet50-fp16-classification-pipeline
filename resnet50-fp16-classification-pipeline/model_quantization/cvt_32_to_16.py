import torch
from torchvision import models
import os

MODEL_PATH = "models/best_model.pth"
SAVE_PATH = "models/best_model_fp16.pth"
NUM_CLASSES = 10  # Update this as needed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)

state_dict = torch.load(MODEL_PATH, map_location=device)

# Handle the case where the model was saved with DataParallel
if "module." in list(state_dict.keys())[0]:
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_state_dict[k[7:]] = v  
    model.load_state_dict(new_state_dict)
else:
    model.load_state_dict(state_dict)

model.to(device)

model = model.half()


torch.save(model.state_dict(), SAVE_PATH)
print(f"FP16 model saved to {SAVE_PATH}")
