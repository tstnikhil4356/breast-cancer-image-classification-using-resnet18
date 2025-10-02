import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders
from model import get_model

def train():
    data_dir = "data/BUSI_split"
    train_loader, val_loader, classes = get_dataloaders(data_dir)

    model = get_model(num_classes=len(classes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)  # only training fc

    for epoch in range(5):  #training
        model.train()
        running_loss, train_correct, train_total = 0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)

        train_acc = 100 * train_correct / train_total
        train_loss = running_loss / len(train_loader)


        model.eval() #validation
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100 * val_correct / val_total
        print(f"Epoch {epoch+1}: "
              f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, "
              f"Val Acc={val_acc:.2f}%")

    #model saving
    torch.save(model.state_dict(), "checkpoints/busi_resnet18.pth")
    print("✅ Model saved to checkpoints/busi_resnet18.pth")

if __name__ == "__main__":
    train()
