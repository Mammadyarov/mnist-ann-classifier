# MNIST Digit Classification with PyTorch

This project implements a simple neural network using PyTorch to classify handwritten digits from the MNIST dataset.

## Dataset
The MNIST dataset contains 70,000 grayscale images of handwritten digits (0–9).

- Training samples: 60,000
- Test samples: 10,000
- Image size: 28x28

## Model Architecture

Fully Connected Neural Network:

Input (784) → Linear(128) → ReLU → Linear(64) → ReLU → Linear(10)

## Training

Optimizer: Adam  
Loss Function: CrossEntropyLoss  
Epochs: 10

## Results

Test Accuracy: ~97–98%

## How to Run

Install dependencies:

```bash
pip install torch torchvision matplotlib