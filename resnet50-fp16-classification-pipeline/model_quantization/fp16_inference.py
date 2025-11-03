import os
import torch
from torchvision import models, transforms
from PIL import Image
from glob import glob

MODEL_PATH = "models/best_model_fp16.pth"
CLASS_NAMES_PATH = "src/class_names.txt"
TEST_ROOT_DIR = "Data/test"
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_class_names(path):
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]


def load_fp16_model(num_classes, model_path):
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model = model.half().to(DEVICE)
    model.eval()
    return model


transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


def predict_image(model, image_path, class_names):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE).half()

    with torch.no_grad():
        outputs = model(tensor)
        _, pred = torch.max(outputs, 1)
        return class_names[pred.item()]


def run_inference():
    class_names = load_class_names(CLASS_NAMES_PATH)
    model = load_fp16_model(num_classes=len(class_names), model_path=MODEL_PATH)

    for class_folder in sorted(os.listdir(TEST_ROOT_DIR)):
        class_path = os.path.join(TEST_ROOT_DIR, class_folder)
        if not os.path.isdir(class_path):
            continue

        print(f"\nProcessing folder: {class_folder}")
        image_paths = sorted(glob(os.path.join(class_path, "*.*")))

        for img_path in image_paths:
            try:
                pred = predict_image(model, img_path, class_names)
                print(f"{os.path.basename(img_path)} -> {pred}")
            except Exception as e:
                print(f"Failed on {img_path}: {e}")


if __name__ == "__main__":
    run_inference()
