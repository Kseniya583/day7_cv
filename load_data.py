from torchvision import datasets, transforms


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

train_ds = datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_ds = datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

print(f"Обучающий набор: {len(train_ds)} изображений")
print(f"Тестовый набор: {len(test_ds)} изображений")
