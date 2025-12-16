# SmartCompression

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8%2B-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**SmartCompression** is a neural network compression framework for deploying deep learning models on resource-constrained devices. It implements state-of-the-art compression techniques including **quantization** and **pruning** for popular CNN architectures.

## ✨ Features

- 🚀 **Unified Training Pipeline**: Train MobileNetV2 and ResNet18 on CIFAR-10/100
- 🔧 **Multiple Compression Methods**: Quantization, Pruning, or Hybrid compression
- 📊 **Comprehensive Evaluation**: Detailed metrics and visualizations
- 💻 **Flexible Deployment**: GPU and CPU training support
- 📈 **Publication-Ready Plots**: Automatic generation of analysis charts

## 🏗️ Project Structure

```
SmartCompression/
├── src/
│   └── SC/
│       ├── common/              # Core modules
│       │   ├── models.py        # MobileNetV2 & ResNet18
│       │   ├── data_loader.py   # CIFAR-10/100 loaders
│       │   ├── training.py      # Training utilities
│       │   ├── compression.py   # Quantization & Pruning
│       │   └── visualization.py # Plotting functions
│       ├── train.py             # Unified training script
│       ├── compress.py          # Model compression script
│       └── evaluate.py          # Evaluation & comparison
├── data/                        # Dataset directory (auto-downloaded)
└── README.md
```

## 📦 Installation

### Prerequisites

- Python 3.7+
- PyTorch 1.8+
- CUDA (optional, for GPU training)

### Setup

```bash
# Clone the repository
git clone https://github.com/Jim-Hu365/SmartCompression.git
cd SmartCompression

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Train a Model

Train MobileNetV2 on CIFAR-10 (GPU):
```bash
cd src/SC
python train.py --model mobilenetv2 --dataset cifar10
```

Train ResNet18 on CIFAR-100 (CPU):
```bash
python train.py --model resnet18 --dataset cifar100 --device cpu
```

**Output**: Trained model saved in `results/[model]_[dataset]_[timestamp]/`
- `best_model.pth` - Best checkpoint
- `training_history.json` - Training metrics
- `training_curves.png` - Loss and accuracy plots

### 2. Compress the Model

Apply quantization and pruning:
```bash
python compress.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --model-path results/mobilenetv2_cifar10_20251215_120000/best_model.pth \
    --method both \
    --prune-amount 0.3
```

**Options**:
- `--method`: `quantization`, `pruning`, or `both`
- `--prune-amount`: Pruning ratio (0.0-1.0, default: 0.3)

### 3. Evaluate and Compare

Compare original vs compressed models:
```bash
python evaluate.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --original-model results/mobilenetv2_cifar10_20231215_120000/best_model.pth \
    --compressed-dir results/mobilenetv2_cifar10_both_20231215_130000/
```

**Output**:
- `evaluation_results.json` - Detailed metrics
- `comparison_table.png` - Metrics comparison table
- `compression_comparison.png` - Visual comparison charts

## 📊 Supported Models

| Model | Parameters | CIFAR-10 Acc | CIFAR-100 Acc |
|-------|-----------|--------------|---------------|
| **MobileNetV2** | ~2.3M | ~93% | ~72% |
| **ResNet18** | ~11M | ~95% | ~78% |

## 🔬 Compression Techniques

### Quantization
Converts 32-bit floating-point weights to 8-bit integers, reducing model size by ~75% with minimal accuracy loss.

### Pruning
Removes unimportant connections based on magnitude, creating sparse networks that are faster and smaller.

### Hybrid (Both)
Combines quantization and pruning for maximum compression while maintaining accuracy.



## 🛠️ Advanced Usage

### Custom Training Configuration

```bash
python train.py \
    --model resnet18 \
    --dataset cifar100 \
    --batch-size 128 \
    --epochs 200 \
    --lr 0.1 \
    --gpu-id 0 \
    --early-stopping \
    --patience 20
```

### Specify GPU

```bash
# Use GPU 0
python train.py --model mobilenetv2 --dataset cifar10 --gpu-id 0

# Force CPU training
python train.py --model mobilenetv2 --dataset cifar10 --device cpu
```

### Custom Data Directory

```bash
python train.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --data-dir /path/to/your/data
```

## 🔧 Command Reference

### `train.py` Options

```
--model            Model architecture: mobilenetv2, resnet18
--dataset          Dataset: cifar10, cifar100
--device           Device: auto, cpu, cuda (default: auto)
--gpu-id           GPU ID to use (default: 0)
--batch-size       Batch size (default: 256)
--epochs           Number of epochs (default: 100)
--lr               Learning rate (default: 0.1)
--num-workers      Data loading workers (default: 4)
--early-stopping   Enable early stopping (default: True)
--patience         Early stopping patience (default: 15)
--data-dir         Data directory (default: ../../data)
--save-dir         Save directory (default: auto-generated)
```

### `compress.py` Options

```
--model            Model architecture (required)
--dataset          Dataset used (required)
--model-path       Path to trained model (required)
--method           Compression method: quantization, pruning, both (default: both)
--prune-amount     Pruning ratio 0.0-1.0 (default: 0.3)
--batch-size       Batch size for evaluation (default: 128)
--num-workers      Data loading workers (default: 2)
--data-dir         Data directory (default: ../../data)
--save-dir         Save directory (default: auto-generated)
```

### `evaluate.py` Options

```
--model            Model architecture (required)
--dataset          Dataset to evaluate (required)
--original-model   Path to original model (required)
--compressed-dir   Directory with compressed models (required)
--batch-size       Batch size for evaluation (default: 128)
--num-workers      Data loading workers (default: 2)
--device           Device: cpu, cuda (default: cpu)
--data-dir         Data directory (default: ../../data)
--save-dir         Save directory (default: auto-generated)
```

## 📖 Core Concepts

### What is Model Compression?

Model compression reduces the computational and memory requirements of deep neural networks, enabling deployment on edge devices like smartphones and IoT devices.

### Why Quantization?

**Quantization** reduces the precision of model parameters from 32-bit floats to 8-bit integers:
- **Reduces memory footprint** by 4x
- **Decreases memory bandwidth** bottleneck
- **Lower power consumption** through integer arithmetic
- **Minimal accuracy degradation** (~1-2% typically)

### Why Pruning?

**Pruning** removes redundant connections in the network:
- **Reduces FLOPs** (floating-point operations)
- **Decreases parameter count** for smaller models
- **Speeds up inference** especially with structured pruning
- **Removes neural network redundancy**

### The Compression-Accuracy Trade-off

Both techniques optimize the balance between:
- **Model Efficiency**: Size, speed, power consumption
- **Model Accuracy**: Prediction performance

Goal: **Maximum compression with minimal accuracy loss**

## 🧪 Reproducibility

All experiments use fixed random seeds for reproducibility. Results may vary slightly due to:
- Hardware differences (GPU vs CPU)
- CUDA version and cuDNN settings
- PyTorch version


## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- MobileNetV2: [Sandler et al., 2018](https://arxiv.org/abs/1801.04381)
- ResNet: [He et al., 2015](https://arxiv.org/abs/1512.03385)
- CIFAR Dataset: [Krizhevsky, 2009](https://www.cs.toronto.edu/~kriz/cifar.html)
- PyTorch Team for the excellent deep learning framework

