import torch
import torch.nn as nn
import torch.optim as optim
import os
import copy

class LRA:
    def __init__(self, model, optimizer, patience, stop_patience, threshold, factor, dwell, save_path=None):
        self.model = model
        self.optimizer = optimizer
        self.patience = patience
        self.stop_patience = stop_patience
        self.threshold = threshold
        self.factor = factor
        self.dwell = dwell
        self.best_weights = copy.deepcopy(model.state_dict())
        self.best_loss = float('inf')
        self.counter = 0
        self.lr_changes = 0
        self.save_path = save_path

    def step(self, val_loss, acc):
        if acc < self.threshold:
            return False

        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_weights = copy.deepcopy(self.model.state_dict())
            self.counter = 0

            if self.save_path:
                torch.save(self.best_weights, self.save_path)
                print(f"Best model saved to {self.save_path}")
        else:
            self.counter += 1

        if self.counter >= self.patience:
            for g in self.optimizer.param_groups:
                g['lr'] *= self.factor
            self.lr_changes += 1
            self.counter = 0
            print(f"Learning rate reduced to {self.optimizer.param_groups[0]['lr']:.6f}")

            if self.dwell:
                print("Restoring best weights due to dwell policy...")
                self.model.load_state_dict(self.best_weights)

            if self.lr_changes >= self.stop_patience:
                print("Early stopping triggered.")
                return True
        return False

def train_model(model, train_loader, val_loader, device, patience, stop_patience, threshold, factor, dwell,
                model_name, freeze, batches, epochs, ask_epoch, save_path=None, model_dir="models"):

    os.makedirs(model_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    lra = LRA(model, optimizer, patience, stop_patience, threshold, factor, dwell, save_path=save_path)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        val_loss = validate(model, val_loader, device)

        print(f"Epoch {epoch}: Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}")

        if epoch % 10 == 0:
            checkpoint_path = os.path.join(model_dir, f"{model_name}_epoch_{epoch}.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint saved at {checkpoint_path}")

        if epoch % ask_epoch ==  0 :
            cont = input("Continue training? (y/n): ")
            if cont.lower() != 'y':
                break

        if lra.step(val_loss, train_acc):
            break

def validate(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
    return total_loss / len(val_loader)
