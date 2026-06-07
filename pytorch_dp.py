import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from opacus import PrivacyEngine

class BenchmarkCNN(nn.Module):
    def __init__(self, in_channels=1, linear_input=512):
        super(BenchmarkCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(linear_input, 128),
            nn.Tanh(),
            nn.Linear(128, 10)
        )
        
    def forward(self, x):
        return self.classifier(self.features(x))

def train_pytorch_dp(dataset_name="mnist", epochs=10, lr=0.01, noise_multiplier=1.1, max_grad_norm=1.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepara transformacoes
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    if dataset_name == "mnist":
        train_data = datasets.MNIST("./data", train=True, download=True, transform=transform)
        in_channels, linear_input = 1, 512
    else:
        train_data = datasets.CIFAR10("./data", train=True, download=True, transform=transform)
        in_channels, linear_input = 3, 800

    train_loader = DataLoader(train_data, batch_size=256, shuffle=True, num_workers=0)

    model = BenchmarkCNN(in_channels=in_channels, linear_input=linear_input).to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr)

    privacy_engine = PrivacyEngine(accountant="rdp")
    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        epsilon = privacy_engine.get_epsilon(delta=1e-5)
        print(f"Epoca {epoch+1} concluida. Epsilon: {epsilon:.4f}")

if __name__ == "__main__":
    train_pytorch_dp("mnist")
