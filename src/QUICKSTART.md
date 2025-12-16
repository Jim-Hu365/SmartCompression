# SmartCompression - Quick Start Guide

## 📁 Project Structure

```
SmartCompression/
├── src/SC/                      # Main framework
│   ├── common/                  # Core modules
│   │   ├── models.py            # MobileNetV2 & ResNet18
│   │   ├── data_loader.py       # CIFAR-10/100 loaders
│   │   ├── training.py          # Training utilities
│   │   ├── compression.py       # Quantization & Pruning
│   │   └── visualization.py     # Plotting functions
│   ├── train.py                 # 🚀 Training script
│   ├── compress.py              # 🔧 Compression script
│   ├── evaluate.py              # 📊 Evaluation script
│   ├── run_pipeline.sh          # Complete pipeline (Bash)
│   └── run_pipeline.ps1         # Complete pipeline (PowerShell)
├── data/                        # Datasets (auto-downloaded)
├── requirements.txt             # Dependencies
├── README.md                    # Full documentation
├── CONTRIBUTING.md              # Contribution guidelines
└── LICENSE                      # MIT License
```

## 🚀 Installation

```bash
git clone https://github.com/Jim-Hu365/SmartCompression.git
cd SmartCompression
pip install -r requirements.txt
```

## 💻 Usage Examples

### Train MobileNetV2 on CIFAR-10

```bash
cd src/SC
python train.py --model mobilenetv2 --dataset cifar10
```

### Train ResNet18 on CIFAR-100 (CPU)

```bash
python train.py --model resnet18 --dataset cifar100 --device cpu --batch-size 128
```

### Compress Trained Model

```bash
python compress.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --model-path results/mobilenetv2_cifar10_20231215_120000/best_model.pth \
    --method both \
    --prune-amount 0.3
```

### Evaluate and Compare

```bash
python evaluate.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --original-model results/mobilenetv2_cifar10_[timestamp]/best_model.pth \
    --compressed-dir results/mobilenetv2_cifar10_both_[timestamp]/
```

### Run Complete Pipeline

**Linux/Mac:**
```bash
cd src/SC
chmod +x run_pipeline.sh
./run_pipeline.sh
```

**Windows PowerShell:**
```powershell
cd src\SC
.\run_pipeline.ps1
```

## 🎯 Key Features

| Feature | Description |
|---------|-------------|
| **Models** | MobileNetV2 (2.3M params), ResNet18 (11M params) |
| **Datasets** | CIFAR-10 (10 classes), CIFAR-100 (100 classes) |
| **Compression** | Quantization (FP32→INT8), Pruning (L1, 30%), Hybrid |
| **Training** | GPU & CPU support, early stopping, auto-save |
| **Evaluation** | Accuracy, size, speed, visualizations |

## 📊 Expected Results

**MobileNetV2 on CIFAR-10:**
- Original: 93.2% acc, 8.9 MB
- Quantization: 92.8% acc, 2.3 MB (↓74%)
- Pruning: 92.1% acc, 6.2 MB (↓30%)
- Both: 91.7% acc, 1.6 MB (↓82%)

## 🔧 Common Commands

### Training Options
```bash
# GPU training
python train.py --model mobilenetv2 --dataset cifar10 --gpu-id 0

# CPU training
python train.py --model mobilenetv2 --dataset cifar10 --device cpu

# Custom hyperparameters
python train.py --model resnet18 --dataset cifar100 \
    --batch-size 128 --epochs 200 --lr 0.1 --patience 20
```

### Compression Options
```bash
# Quantization only
python compress.py --model mobilenetv2 --dataset cifar10 \
    --model-path [path] --method quantization

# Pruning only
python compress.py --model mobilenetv2 --dataset cifar10 \
    --model-path [path] --method pruning --prune-amount 0.5

# Both methods
python compress.py --model mobilenetv2 --dataset cifar10 \
    --model-path [path] --method both --prune-amount 0.3
```

## 📂 Output Structure

After running the pipeline, you'll have:

```
results/
├── mobilenetv2_cifar10_[timestamp]/      # Training results
│   ├── best_model.pth                    # Best checkpoint
│   ├── final_model.pth                   # Final checkpoint
│   ├── training_history.json             # Metrics
│   └── training_curves.png               # Loss/accuracy plots
│
├── mobilenetv2_cifar10_both_[timestamp]/ # Compression results
│   ├── compressed_model_quantization.pth
│   ├── compressed_model_pruning.pth
│   ├── compressed_model_both.pth
│   └── compression_results.json
│
└── evaluation_mobilenetv2_cifar10_[ts]/  # Evaluation results
    ├── evaluation_results.json
    ├── comparison_table.png
    └── compression_comparison.png
```

## 🐛 Troubleshooting

**CUDA out of memory:**
```bash
python train.py --batch-size 128  # Reduce batch size
```

**CPU too slow:**
```bash
python train.py --device cuda --gpu-id 0  # Use GPU
```

**Dataset not found:**
- First run will auto-download CIFAR datasets to `data/`
- Ensure internet connection for initial download

## 📚 Documentation

- Full documentation: [README.md](../../README.md)
- Detailed API: [src/SC/README.md](README.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md)

## 📧 Support

- Open an issue on GitHub
- Check existing issues for solutions
- Read the documentation

---

**Happy Compressing! 🚀**
