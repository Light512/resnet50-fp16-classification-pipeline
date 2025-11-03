import torchvision.models as models
import torch.nn as nn
import torch
import os

def get_model(name, num_classes, use_last_trained=False, last_trained_model_path=None):
    if name == "resnet50":
        model = models.resnet50(pretrained=True)
    else:
        raise ValueError("Model architecture not supported.")

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if use_last_trained:
        if last_trained_model_path is None or not os.path.exists(last_trained_model_path):
            print("Path to trained model not found. Proceeding with default pretrained model.")
        else:
            print("Loading weights from the specified trained model path.")
            state_dict = torch.load(last_trained_model_path, map_location="cpu")
            try:
                model.load_state_dict(state_dict)
                print("Loaded model state dict successfully.")
            except RuntimeError as e:
                if "Missing key(s) in state_dict" in str(e):
                    from collections import OrderedDict
                    new_state_dict = OrderedDict()
                    for k, v in state_dict.items():
                        if k.startswith("module."):
                            new_state_dict[k[7:]] = v
                        else:
                            new_state_dict[k] = v
                    model.load_state_dict(new_state_dict)
                    print("Loaded DataParallel model state dict successfully.")
                else:
                    raise e

    return model
