import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import GPT2LMHeadModel, AutoTokenizer

class MNISTLoader:
    def __init__(self, batch_size=64, train=True):
        self.file_list = os.listdir('./data/MNIST/raw')  # List files in the directory
        self.current_file_index = 0
        self.batch_size = batch_size
        self.train = train
        self.loader = None

    def load_next_file(self):
        if self.current_file_index < len(self.file_list):
            file_name = self.file_list[self.current_file_index]
            self.dataset = datasets.MNIST(root=os.path.join('./data/MNIST/raw', file_name), train=self.train, download=False,
                                           transform=transforms.ToTensor())
            self.loader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)
            self.current_file_index += 1
        else:
            self.dataset = None
            self.loader = None

    def __iter__(self):
        self.load_next_file()  # Load the first file
        return self

    def __next__(self):
        if self.loader is None or len(self.loader) == 0:
            self.load_next_file()  # Load the next file if needed
            if self.loader is None:
                raise StopIteration  # No more files to process
        return next(self.loader)  # Get the next batch of data

    def __len__(self):
        total_samples = 0
        for file_name in self.file_list:
            dataset = datasets.MNIST(root=os.path.join('./data/MNIST/raw', file_name), train=self.train, download=False,
                                      transform=transforms.ToTensor())
            total_samples += len(dataset)
        return total_samples  # Return the total number of samples across all files

    def __getitem__(self, index):
        # This method may need to be adjusted based on how you want to access specific samples
        raise NotImplementedError("Direct indexing is not supported in this implementation.")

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