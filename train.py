import torch
import torch.nn as nn
import torch.optim as optim
import transformers
from torch.utils.data import DataLoader
from transformers import DeepseekV3ForCausalLM, DeepseekV3Config
from datasets import load_dataset  # Assuming you are using Hugging Face datasets
from factory.dataset import SubsetLoader  # Import the SubsetLoader class

# Load and preprocess the dataset using SubsetLoader
tokenizer = transformers.AutoTokenizer.from_pretrained('gpt2')  # Load the tokenizer for your model
dataset_loader = SubsetLoader(
    batch_size=64,
    sequence_length=128,  # Adjust based on your requirements
    tokenizer=tokenizer,
    split='train',  # Specify the split you want to load
)

# Create a DataLoader
train_loader = DataLoader(dataset_loader, batch_size=64)

# Instantiate the model
config = DeepseekV3Config.from_pretrained('DeepSeek-AI/DeepSeekV3')  # Load your model configuration
model = DeepseekV3ForCausalLM(config)
model.train()  # Set the model to training mode

# Set up the optimizer and loss function
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()  # Or appropriate loss function for your task

# Training loop
num_epochs = 5
for epoch in range(num_epochs):
    for batch in train_loader:
        inputs = batch['input_ids']  # Adjust based on your dataset structure
        labels = inputs  # Assuming labels are the same as inputs for language modeling

        optimizer.zero_grad()  # Reset gradients
        outputs = model(inputs)  # Forward pass
        loss = criterion(outputs.logits.view(-1, model.config.vocab_size), labels.view(-1))  # Calculate loss
        loss.backward()  # Backpropagation
        optimizer.step()  # Update weights

        print(f'Batch Loss: {loss.item():.4f}')  # Print loss for the current batch

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')  # Ensure 'loss' is defined here

# Save the model
model.save_pretrained('./models/trained-model')  # Specify where to save the model