import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


root = "data"
size = 96           
batch_size = 8      
num_epochs = 2 
learning_rate = 1e-3


train_tf = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

eval_tf = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])


train_ds = datasets.CIFAR10(
    root=root,
    train=True,
    download=False,  
    transform=train_tf
)

test_ds = datasets.CIFAR10(
    root=root,
    train=False,
    download=False,  
    transform=eval_tf
)


train_size = int(0.8 * len(train_ds))
val_size = len(train_ds) - train_size
train_subset, val_subset = random_split(train_ds, [train_size, val_size])


train_dl = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
val_dl = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используется устройство: {device}")


weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)



for param in model.parameters():
    param.requires_grad = False


model.fc = nn.Linear(model.fc.in_features, 10)
model.to(device)


loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=learning_rate)


for epoch in range(num_epochs):
    
    model.train()
    total_loss, seen = 0.0, 0
    for images, labels in train_dl:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        seen += labels.size(0)
    train_loss = total_loss / seen
    print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}")

    
    model.eval()
    val_loss, val_seen = 0.0, 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_dl:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            val_loss += loss.item() * labels.size(0)
            val_seen += labels.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    val_loss_avg = val_loss / val_seen
    val_acc = 100. * correct / total
    print(f"Validation Loss: {val_loss_avg:.4f}, Accuracy: {val_acc:.2f}%")


model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for images, labels in test_dl:
        images = images.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        y_pred.extend(predicted.cpu().tolist())
        y_true.extend(labels.tolist())


print("\nClassification Report:")
print(classification_report(
    y_true, y_pred,
    target_names=['airplane', 'automobile', 'bird', 'cat', 'deer',
                'dog', 'frog', 'horse', 'ship', 'truck'],
    zero_division=0
))


disp = ConfusionMatrixDisplay.from_predictions(
    y_true, y_pred,
    display_labels=['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck'],
    xticks_rotation=45,
    cmap="Blues"
)
plt.figure(figsize=(10, 8))
disp.plot()
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=160)
plt.show()


torch.save({
    "state_dict": model.state_dict(),
    "classes": ['airplane', 'automobile', 'bird', 'cat', 'deer',
              'dog', 'frog', 'horse', 'ship', 'truck']
}, "classifier.pt")

print("Обучение завершено. Модель сохранена как 'classifier.pt'")
