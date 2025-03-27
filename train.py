import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# CNN Model for MNIST
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)  # 10 classes for MNIST

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)  # Flatten
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Dataset loader
class MNISTLoader:
    def __init__(self, batch_size=64, train=True):
        self.dataset = datasets.MNIST(root='./data/MNIST/raw', train=train, download=True,
                                       transform=transforms.ToTensor())
        self.loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

    def __iter__(self):
        return iter(self.loader)

    def __len__(self):
        return len(self.dataset)  # Return the total number of samples

    def __getitem__(self, index):
        return self.dataset[index]  # Return the data sample for the given index

# DataLoader
dataset_loader = MNISTLoader(batch_size=64)  # Use a smaller batch size
train_loader = DataLoader(dataset_loader, batch_size=64)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNNModel().to(device)
model.train()

# Optimizer and loss
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Training loop
num_epochs = 5
for epoch in range(num_epochs):
    epoch_loss = 0.0
    batch_count = 0

    for batch in train_loader:
        inputs, labels = batch  # Adjust based on your dataset structure
        inputs = inputs.to(device)  # No need to convert to long, as image data is float32
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        batch_count += 1

    if batch_count > 0:
        avg_loss = epoch_loss / batch_count
        print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}')
    else:
        print(f'Epoch [{epoch+1}/{num_epochs}], No data processed.')

# Save model
save_path = './models/cnn_model'
torch.save(model.state_dict(), save_path)
