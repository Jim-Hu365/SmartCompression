# SmartCompression

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8%2B-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Neural network compression framework for efficient deep learning deployment on resource-constrained devices.

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/Jim-Hu365/SmartCompression.git
cd SmartCompression
pip install -r requirements.txt
```

### Train a Model
```bash
cd src/SC
python train.py --model mobilenetv2 --dataset cifar10
```

### Compress the Model
```bash
python compress.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --model-path results/mobilenetv2_cifar10_[timestamp]/best_model.pth \
    --method both
```

### Evaluate Performance
```bash
python evaluate.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --original-model results/[original]/best_model.pth \
    --compressed-dir results/[compressed]/
```

## 📋 Features

- ✅ **Multiple Architectures**: MobileNetV2 & ResNet18
- ✅ **Multiple Datasets**: CIFAR-10 & CIFAR-100
- ✅ **Compression Methods**: Quantization, Pruning, and Hybrid
- ✅ **Flexible Training**: GPU and CPU support
- ✅ **Comprehensive Evaluation**: Detailed metrics and visualizations
- ✅ **Publication-Ready**: Automatic generation of analysis charts


## 📖 Documentation

For complete documentation, see [src/SC/README.md](src/SC/README.md)

## 🔧 Customization Guide

### Adding a New Model

To add your own model architecture:

1. **Define the model** in `src/SC/common/models.py`:
```python
class YourModel(nn.Module):
    def __init__(self, num_classes=10):
        super(YourModel, self).__init__()
        # Your architecture here
        
    def forward(self, x):
        # Your forward pass
        return x
```

2. **Register in `get_model()` function**:
```python
def get_model(model_name, num_classes=10):
    if model_name == 'yourmodel':
        return YourModel(num_classes=num_classes)
    # ... existing models
```

3. **Use it**:
```bash
python train.py --model yourmodel --dataset cifar10
```

### Adding a New Dataset

To support a new dataset:

1. **Create data loader** in `src/SC/common/data_loader.py`:
```python
def get_your_dataset_loaders(batch_size=128, num_workers=2, data_dir='../../data'):
    # Define transforms
    transform_train = transforms.Compose([...])
    transform_test = transforms.Compose([...])
    
    # Load dataset
    train_set = YourDataset(root=data_dir, train=True, transform=transform_train)
    test_set = YourDataset(root=data_dir, train=False, transform=transform_test)
    
    # Create loaders
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, test_loader
```

2. **Update scripts** to support the new dataset in `train.py`, `compress.py`, `evaluate.py`:
```python
# Add to argparse choices
parser.add_argument('--dataset', choices=['cifar10', 'cifar100', 'yourdataset'])

# Add to data loading logic
if args.dataset == 'yourdataset':
    train_loader, test_loader = get_your_dataset_loaders(...)
    num_classes = YOUR_NUM_CLASSES
```

### Modifying Compression Methods

To customize compression techniques:

**Quantization** - Edit `src/SC/common/compression.py`:
```python
def apply_dynamic_quantization(model):
    # Modify quantization settings
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},  # Add/remove layer types
        dtype=torch.qint8  # Change precision
    )
    return quantized_model
```

**Pruning** - Edit `src/SC/common/compression.py`:
```python
def apply_pruning(model, amount=0.3):
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            # Change pruning method
            prune.l1_unstructured(module, name='weight', amount=amount)
            # Or use: prune.random_unstructured, prune.ln_structured, etc.
```

### Adjusting Training Hyperparameters

**Via Command Line** (Recommended):
```bash
python train.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --batch-size 256 \
    --epochs 200 \
    --lr 0.1 \
    --patience 20
```

**In Code** - Edit `src/SC/common/training.py`:
```python
def train_model(...):
    # Modify optimizer
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    
    # Modify learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Modify loss function
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

### Key Configuration Files

| What to Modify | Where to Edit |
|----------------|---------------|
| **Model architectures** | `src/SC/common/models.py` |
| **Data loaders** | `src/SC/common/data_loader.py` |
| **Training logic** | `src/SC/common/training.py` |
| **Compression methods** | `src/SC/common/compression.py` |
| **Visualization** | `src/SC/common/visualization.py` |
| **Main scripts** | `src/SC/train.py`, `compress.py`, `evaluate.py` |

### Quick Examples

**Change batch size:**
```bash
python train.py --batch-size 128  # Default: 256
```

**Use different GPU:**
```bash
python train.py --gpu-id 1  # Use GPU 1 instead of GPU 0
```

**Adjust pruning amount:**
```bash
python compress.py --prune-amount 0.5  # 50% pruning (default: 0.3)
```

**Train longer:**
```bash
python train.py --epochs 200 --patience 30
```

## 🏗️ Project Structure

```
SmartCompression/
├── src/SC/
│   ├── common/          # Core modules
│   ├── train.py         # Unified training script
│   ├── compress.py      # Compression pipeline
│   └── evaluate.py      # Evaluation & comparison
├── data/                # Dataset directory (auto-downloaded)
├── requirements.txt     # Python dependencies
└── README.md
```

## 💡 What is Model Compression?

Model compression reduces the computational and memory requirements of deep neural networks:

- **Quantization**: Reduces precision from FP32 to INT8 (↓75% size)
- **Pruning**: Removes unimportant connections (↓30-50% parameters)
- **Goal**: Deploy models on edge devices (phones, IoT) while maintaining accuracy

## 🔬 Supported Models & Datasets

| Model | Parameters | CIFAR-10 | CIFAR-100 |
|-------|-----------|----------|-----------|
| MobileNetV2 | 2.3M | ~93% | ~72% |
| ResNet18 | 11.2M | ~95% | ~78% |


## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [MobileNetV2](https://arxiv.org/abs/1801.04381) - Sandler et al., 2018
- [ResNet](https://arxiv.org/abs/1512.03385) - He et al., 2015
- [CIFAR Dataset](https://www.cs.toronto.edu/~kriz/cifar.html) - Krizhevsky, 2009
- PyTorch Team for the excellent framework


