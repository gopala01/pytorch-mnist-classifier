# Simple PyTorch MNIST Classifier

This project demonstrates a minimal PyTorch workflow by training a simple neural network on the MNIST handwritten digits dataset.  
It covers the essential components of deep learning with PyTorch, including:

- Dataset loading and preprocessing
- Model definition using `nn.Module`
- Loss function and optimizer setup
- Training loop (forward pass, loss, backward pass, weight updates)
- Evaluation of model accuracy

---

## Features

- Uses the MNIST dataset (downloaded automatically)
- Implements a fully connected neural network with ReLU activation
- Trains using CrossEntropyLoss and the Adam optimizer

---

## Installation

```bash
git clone https://github.com/gopala01/pytorch-mnist-classifier.git
cd pytorch-mnist-classifier
pip install -r requirements.txt
python train.py
```
