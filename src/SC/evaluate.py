# Evaluates compressed models and generates comparison visualizations

import torch
import os
import sys
import json
import argparse
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from SC.common.models import get_model
from SC.common.data_loader import get_cifar10_loaders, get_cifar100_loaders
from SC.common.compression import evaluate_model, get_model_size
from SC.common.visualization import create_comparison_table, plot_compression_comparison


def load_model(model_arch, num_classes, model_path, device):
    """Load a model from checkpoint"""
    model = get_model(model_arch, num_classes=num_classes)
    
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    return model.to(device)


def main():
    parser = argparse.ArgumentParser(description='Evaluate and compare models')
    
    # Model and dataset
    parser.add_argument('--model', type=str, required=True,
                        choices=['mobilenetv2', 'resnet18'],
                        help='Model architecture')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['cifar10', 'cifar100'],
                        help='Dataset to evaluate on')
    
    # Model paths
    parser.add_argument('--original-model', type=str, required=True,
                        help='Path to original trained model')
    parser.add_argument('--compressed-dir', type=str, required=True,
                        help='Directory containing compressed models')
    
    # Evaluation settings
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for evaluation (default: 128)')
    parser.add_argument('--num-workers', type=int, default=2,
                        help='Number of data loading workers (default: 2)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device for evaluation (default: cpu)')
    
    # Paths
    parser.add_argument('--data-dir', type=str, default='../../data',
                        help='Data directory (default: ../../data)')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='Save directory (default: auto-generated)')
    
    args = parser.parse_args()
    
    # Print header
    print("="*80)
    print(f"Model Evaluation & Comparison")
    print(f"{args.model.upper()} on {args.dataset.upper()}")
    print("="*80)
    
    # Setup device
    device = torch.device(args.device)
    print(f"\nDevice: {device}")
    
    # Setup paths
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), args.data_dir))
    
    if args.save_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(
            os.path.dirname(__file__),
            'results',
            f'evaluation_{args.model}_{args.dataset}_{timestamp}'
        )
    else:
        save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\nConfiguration:")
    print(f"  Model: {args.model}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Original model: {args.original_model}")
    print(f"  Compressed dir: {args.compressed_dir}")
    print(f"  Save directory: {save_dir}")
    
    # Load data
    print(f"\nLoading {args.dataset.upper()} dataset...")
    if args.dataset == 'cifar10':
        _, test_loader = get_cifar10_loaders(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            data_dir=data_dir
        )
        num_classes = 10
    else:  # cifar100
        _, test_loader = get_cifar100_loaders(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            data_dir=data_dir
        )
        num_classes = 100
    
    print(f"Test batches: {len(test_loader)}")
    
    # Evaluate original model
    print("\n" + "="*80)
    print("Evaluating Original Model")
    print("="*80)
    
    original_model = load_model(args.model, num_classes, args.original_model, device)
    original_acc, original_time = evaluate_model(original_model, test_loader, device)
    original_size = get_model_size(original_model)
    
    print(f"\nOriginal Model:")
    print(f"  Accuracy: {original_acc:.2f}%")
    print(f"  Size: {original_size:.2f} MB")
    print(f"  Inference time: {original_time:.2f} ms")
    
    results = {
        'original': {
            'accuracy': original_acc,
            'model_size_mb': original_size,
            'inference_time_ms': original_time,
            'size_reduction_percent': 0.0,
            'speedup': 1.0
        }
    }
    
    # Find all compressed models
    compressed_models = {}
    for method in ['quantization', 'pruning', 'both']:
        model_file = os.path.join(args.compressed_dir, f'compressed_model_{method}.pth')
        if os.path.exists(model_file):
            compressed_models[method] = model_file
    
    if not compressed_models:
        print("\nWarning: No compressed models found!")
        print(f"Looking for files like: compressed_model_*.pth in {args.compressed_dir}")
    
    # Evaluate each compressed model
    for method, model_path in compressed_models.items():
        print("\n" + "="*80)
        print(f"Evaluating {method.upper()}")
        print("="*80)
        
        compressed_model = load_model(args.model, num_classes, model_path, device)
        comp_acc, comp_time = evaluate_model(compressed_model, test_loader, device)
        comp_size = get_model_size(compressed_model)
        
        size_reduction = ((original_size - comp_size) / original_size) * 100
        speedup = original_time / comp_time if comp_time > 0 else 1.0
        
        results[method] = {
            'accuracy': comp_acc,
            'model_size_mb': comp_size,
            'inference_time_ms': comp_time,
            'size_reduction_percent': size_reduction,
            'speedup': speedup
        }
        
        print(f"\n{method.upper()} Model:")
        print(f"  Accuracy: {comp_acc:.2f}% (Δ {comp_acc - original_acc:+.2f}%)")
        print(f"  Size: {comp_size:.2f} MB (↓{size_reduction:.1f}%)")
        print(f"  Inference: {comp_time:.2f} ms ({speedup:.2f}x)")
    
    # Save results
    results_file = os.path.join(save_dir, 'evaluation_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\n\nResults saved to: {results_file}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Comparison table
    table_path = os.path.join(save_dir, 'comparison_table.png')
    create_comparison_table(results, table_path)
    print(f"  - Comparison table: {table_path}")
    
    # Comparison plots
    plot_path = os.path.join(save_dir, 'compression_comparison.png')
    plot_compression_comparison(results, plot_path)
    print(f"  - Comparison plots: {plot_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("Evaluation Complete!")
    print("="*80)
    
    print("\nSummary Table:")
    print("-" * 80)
    print(f"{'Method':<15} {'Accuracy':<12} {'Size (MB)':<12} {'Inference (ms)':<15}")
    print("-" * 80)
    
    for method, metrics in results.items():
        acc = metrics['accuracy']
        size = metrics['model_size_mb']
        time = metrics['inference_time_ms']
        print(f"{method:<15} {acc:>6.2f}%      {size:>6.2f}       {time:>8.2f}")
    
    print("-" * 80)
    
    # Best compression
    if len(results) > 1:
        best_method = max(
            [k for k in results.keys() if k != 'original'],
            key=lambda k: results[k]['accuracy'] - results[k]['size_reduction_percent'] / 100
        )
        print(f"\nBest compression method: {best_method.upper()}")
        print(f"  Accuracy: {results[best_method]['accuracy']:.2f}%")
        print(f"  Size reduction: {results[best_method]['size_reduction_percent']:.1f}%")
        print(f"  Speedup: {results[best_method]['speedup']:.2f}x")


if __name__ == '__main__':
    main()
