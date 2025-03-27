import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import GPT2LMHeadModel, AutoTokenizer

class MNISTLoader:
    def __init__(self, batch_size=64, train=True):
        self.dataset = datasets.MNIST(root='./data/MNIST/raw', train=train, download=True,
                                       transform=transforms.ToTensor())
        self.loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

    def __iter__(self):
        return iter(self.loader)

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')

# Dataset loader
dataset_loader = MNISTLoader(batch_size=64)

# DataLoader
train_loader = DataLoader(dataset_loader, batch_size=64)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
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
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs.logits.view(-1, model.config.vocab_size), labels.view(-1))
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        batch_count += 1

    if batch_count > 0:
        avg_loss = epoch_loss / batch_count
        print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}')
    else:
        print(f'Epoch [{epoch+1}/{num_epochs}], No data processed.')

# Save model and tokenizer
save_path = './models/trained-model'
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)