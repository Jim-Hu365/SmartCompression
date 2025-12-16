#!/bin/bash
# Example: Complete training and compression pipeline for MobileNetV2 on CIFAR-10

echo "==================================="
echo "SmartCompression Pipeline Example"
echo "==================================="

cd "$(dirname "$0")/SC"

# Step 1: Train the model
echo ""
echo "Step 1: Training MobileNetV2 on CIFAR-10..."
python train.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --epochs 100 \
    --batch-size 256 \
    --device auto

# Get the latest results directory
TRAIN_DIR=$(ls -td results/mobilenetv2_cifar10_* | head -1)
echo "Training completed. Results saved to: $TRAIN_DIR"

# Step 2: Compress the model
echo ""
echo "Step 2: Compressing the trained model..."
python compress.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --model-path "$TRAIN_DIR/best_model.pth" \
    --method both \
    --prune-amount 0.3

# Get the latest compression directory
COMPRESS_DIR=$(ls -td results/mobilenetv2_cifar10_both_* | head -1)
echo "Compression completed. Results saved to: $COMPRESS_DIR"

# Step 3: Evaluate and compare
echo ""
echo "Step 3: Evaluating and comparing models..."
python evaluate.py \
    --model mobilenetv2 \
    --dataset cifar10 \
    --original-model "$TRAIN_DIR/best_model.pth" \
    --compressed-dir "$COMPRESS_DIR"

echo ""
echo "==================================="
echo "Pipeline completed successfully!"
echo "==================================="
echo ""
echo "Results:"
echo "  Training: $TRAIN_DIR"
echo "  Compression: $COMPRESS_DIR"
echo "  Evaluation: results/evaluation_mobilenetv2_cifar10_*"
