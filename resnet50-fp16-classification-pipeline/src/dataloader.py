import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

image_size = 224

def get_data_loaders(data_dir='Data', batch_size=32):
    train_path = os.path.join(data_dir, "train")
    val_path = os.path.join(data_dir, "test")

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  
                             std=[0.229, 0.224, 0.225])   
    ])

    train_dataset = datasets.ImageFolder(root=train_path, transform=transform)
    val_dataset = datasets.ImageFolder(root=val_path, transform=transform)
    class_names = train_dataset.classes
    os.makedirs("src", exist_ok=True)
    with open("src/class_names.txt", "w") as f:
        for cls in class_names:
            f.write(cls + "\n")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,  
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    return train_loader, val_loader
