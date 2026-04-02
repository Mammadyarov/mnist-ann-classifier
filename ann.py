'''
Problem: Handwritten digit classification using the MNIST dataset
'''

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Select device: use GPU if available, otherwise fall back to CPU
device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
# print(device)

# Load and prepare the MNIST dataset
def get_data_loaders(batch_size=64):  # batch_size = number of samples processed per iteration
    transform = transforms.Compose([
        transforms.ToTensor(),              # Convert images to PyTorch tensors
        transforms.Normalize((0.5), (0.5)) # Normalize pixel values
    ])

    # Download and create training and test datasets
    train_set = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    # Create data loaders for batch processing
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

train_loader, test_loader = get_data_loaders()

# Visualize sample images from the dataset
def virsualize_samples(loader, n):
    images, labels = next(iter(loader))
    fig, axes = plt.subplots(1, n, figsize=(10, 5))
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap="gray")
        axes[i].set_title(f'Label: {labels[i].item()}')
        axes[i].axis("off")
    plt.show()

# virsualize_samples(train_loader, 5)


# Define a simple fully connected neural network
class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()

        # Flatten 28x28 images into a 1D vector
        self.flatten = nn.Flatten()

        # Fully connected layers
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)  # Output layer for 10 digit classes

    def forward(self, x):
        # Define the forward pass
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)

        return x

# model = NeuralNetwork().to(device)

# Define loss function and optimizer
define_loss_and_optimazer = lambda model: (
    nn.CrossEntropyLoss(),                    # Loss for multi-class classification
    optim.Adam(model.parameters(), lr=0.001) # Adam optimizer for parameter updates
)

# criterion, optimizer = define_loss_and_optimazer(model)

# Train the model
def train_model(model, train_loader, criterion, optimizer, epochs=10):
    model.train()
    train_loses = []

    for epoch in range(epochs):
        total_loss = 0

        for images, labels in train_loader:
            # Move data to the selected device
            images, labels = images.to(device), labels.to(device)

            # Reset gradients from the previous step
            optimizer.zero_grad()

            # Forward pass: compute predictions
            predictions = model(images)

            # Compute loss
            loss = criterion(predictions, labels)

            # Backward pass: compute gradients
            loss.backward()

            # Update model parameters
            optimizer.step()

            total_loss = total_loss + loss.item()

        # Calculate average loss for the epoch
        avg_loss = total_loss / len(train_loader)
        train_loses.append(avg_loss)
        print(f'Epoch: {epoch+1}/{epochs}, Loss: {avg_loss:.3f}')

    # Plot training loss over epochs
    plt.figure()
    plt.plot(range(1, epochs + 1), train_loses, marker='o', linestyle='-', label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.legend()
    plt.show()


# train_model(model, train_loader, criterion, optimizer, epochs=5)

# Evaluate the model on the test set
def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0

    # Disable gradient computation during evaluation
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images)

            # Select the class with the highest score
            _, predicted = torch.max(predictions, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Test Accuracy: {100 * correct / total:.3f}%")

# test_model(model, test_loader)

# Main execution block
if __name__ == "__main__":
    # Load dataset
    train_loader, test_loader = get_data_loaders()

    # Display sample images
    virsualize_samples(train_loader, 5)

    # Initialize model
    model = NeuralNetwork().to(device)

    # Initialize loss function and optimizer
    criterion, optimizer = define_loss_and_optimazer(model)

    # Train the model
    train_model(model, train_loader, criterion, optimizer)

    # Test the trained model
    test_model(model, test_loader)