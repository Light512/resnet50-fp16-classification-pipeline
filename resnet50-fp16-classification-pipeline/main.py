from train.trainer import train_model
from src.model import get_model
from src.dataloader import get_data_loaders
from utils.utils import set_seed
import torch

if __name__ == "__main__":
    set_seed(42)

    train_loader, val_loader = get_data_loaders(
    data_dir="Data",
    batch_size=32
        )
    use_last_trained = True
    last_trained_model_path = "models/best_model.pth"

    model = get_model(
        name="resnet50",
        num_classes=10,
        use_last_trained=use_last_trained,
        last_trained_model_path=last_trained_model_path
        )


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        model = torch.nn.DataParallel(model)


    model = model.to(device)

    train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    device=device,
    patience=3,
    stop_patience=2,
    threshold=0.85,
    factor=0.5,
    dwell=True,
    model_name="resnet50",
    freeze=False,
    batches=len(train_loader),
    epochs=25,
    ask_epoch=10,
    save_path="models/best_model.pth",
    model_dir="models"
)

