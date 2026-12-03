# Fashion-MNIST-CNN-Classifier
A convolutional neural network built with PyTorch to classify clothing images from the [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) dataset into 10 categories.

## Results

| Metric | Value |
|---|---|
| Validation accuracy | **~88.7%** after 5 epochs |
| Training cost | 298 → 162 |
| Model | CNN with Batch Normalization |

![Cost and accuracy per epoch](images/training_results.png)

## Dataset

Fashion-MNIST contains 70,000 grayscale images (28×28) of clothing items from Zalando:

- 60,000 training images
- 10,000 test images (used for validation)
- 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

The dataset downloads automatically through `torchvision.datasets.FashionMNIST`.

## Approach

1. **Preprocessing:** resize images to 16×16 and convert them to tensors using `transforms.Compose`.
2. **Model:** a two-layer CNN with batch normalization.
3. **Training:** SGD (learning rate 0.1) with cross-entropy loss, batch size 100, for 5 epochs.
4. **Evaluation:** validation accuracy computed after each epoch.

### Architecture

```
Input (1×16×16)
 → Conv2d(1→16, kernel 5, padding 2) → BatchNorm2d → ReLU → MaxPool(2)   # 16×8×8
 → Conv2d(16→32, kernel 5, padding 2) → BatchNorm2d → ReLU → MaxPool(2)  # 32×4×4
 → Flatten (512)
 → Linear(512→10) → BatchNorm1d
 → Output (10 classes)
```

A version without batch normalization (`CNN`) is also included for comparison.

## Getting Started

### Requirements

- Python 3.9+
- PyTorch
- torchvision
- matplotlib

### Installation

```bash
git clone https://github.com/<your-username>/fashion-mnist-cnn-pytorch.git
cd fashion-mnist-cnn-pytorch
pip install torch torchvision matplotlib
```

### Run

```bash
jupyter notebook FashionMNISTProject.ipynb
```

Run all cells in order. The dataset downloads on the first run.

## Project Structure

```
fashion-mnist-cnn-pytorch/
├── FashionMNISTProject.ipynb   # Notebook: data loading, model, training, plots
├── images/
│   ├── sample_images.png       # Sample validation images
│   └── training_results.png    # Cost and accuracy plot
└── README.md
```

## Skills Demonstrated

- Image preprocessing with torchvision transforms
- Building custom `nn.Module` CNN classes in PyTorch
- Batch normalization, ReLU activation and max pooling
- Training loops with `DataLoader`, SGD and cross-entropy loss
- Model evaluation and visualizing training progress

## Acknowledgments

- Dataset: [Zalando Research – Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- Built as the final project for the IBM Skills Network deep learning with PyTorch course on Coursera.
