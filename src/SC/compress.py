# Applies quantization and/or pruning to trained models
import torch
import os
import sys
import json
import argparse
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from SC.common.models import get_model
from SC.common.data_loader import get_cifar10_loaders, get_cifar100_loaders
from SC.common.compression import compress_model


def find_model_file(model_dir):
    """Find the best model file in a directory"""
    best_model = os.path.join(model_dir, 'best_model.pth')
    final_model = os.path.join(model_dir, 'final_model.pth')
    
    if os.path.exists(best_model):
        return best_model
    elif os.path.exists(final_model):
        return final_model
    else:
        # Look for any .pth file
        for file in os.listdir(model_dir):
            if file.endswith('.pth'):
                return os.path.join(model_dir, file)
    
    raise FileNotFoundError(f"No model file found in {model_dir}")


def main():
    parser = argparse.ArgumentParser(description='Compress trained neural networks')
    
    # Model and dataset
    parser.add_argument('--model', type=str, required=True,
                        choices=['mobilenetv2', 'resnet18'],
                        help='Model architecture')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['cifar10', 'cifar100'],
                        help='Dataset used for training')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to trained model file or directory')
    
    # Compression methods
    parser.add_argument('--method', type=str, default='both',
                        choices=['quantization', 'pruning', 'both'],
                        help='Compression method (default: both)')
    parser.add_argument('--prune-amount', type=float, default=0.3,
                        help='Amount of pruning (0.0-1.0, default: 0.3)')
    
    # Evaluation settings
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for evaluation (default: 128)')
    parser.add_argument('--num-workers', type=int, default=2,
                        help='Number of data loading workers (default: 2)')
    
    # Paths
    parser.add_argument('--data-dir', type=str, default='../../data',
                        help='Data directory (default: ../../data)')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='Save directory (default: auto-generated)')
    
    args = parser.parse_args()
    
    print("="*80)
    print(f"Model Compression Pipeline")
    print(f"{args.model.upper()} on {args.dataset.upper()}")
    print("="*80)
    
    # Device (compression typically on CPU)
    device = torch.device('cpu')
    print(f"\nDevice: {device}")
    
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), args.data_dir))
    
    # model file
    if os.path.isdir(args.model_path):
        model_file = find_model_file(args.model_path)
        print(f"Found model: {model_file}")
    elif os.path.isfile(args.model_path):
        model_file = args.model_path
    else:
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    
    # Setup save directory
    if args.save_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(
            os.path.dirname(__file__),
            'results',
            f'{args.model}_{args.dataset}_{args.method}_{timestamp}'
        )
    else:
        save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    
    # Print configuration
    print(f"\nConfiguration:")
    print(f"  Model: {args.model}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Model path: {model_file}")
    print(f"  Method: {args.method}")
    print(f"  Prune amount: {args.prune_amount}")
    print(f"  Data directory: {data_dir}")
    print(f"  Save directory: {save_dir}")
    
    # Load data
    print(f"\nLoading {args.dataset.upper()} dataset...")
    if args.dataset == 'cifar10':
        train_loader, test_loader = get_cifar10_loaders(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            data_dir=data_dir
        )
        num_classes = 10
    else:  # cifar100
        train_loader, test_loader = get_cifar100_loaders(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            data_dir=data_dir
        )
        num_classes = 100
    
    # Create model
    print(f"\nLoading {args.model} model...")
    model = get_model(args.model, num_classes=num_classes)
    
    # Load trained weights
    checkpoint = torch.load(model_file, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    print("Model loaded successfully")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Original parameters: {total_params:,}")
    
    # Apply compression
    print("\n" + "="*80)
    print(f"Applying {args.method}...")
    print("="*80 + "\n")
    
    if args.method == 'quantization':
        methods = ['quantization']
    elif args.method == 'pruning':
        methods = ['pruning']
    else:  # both
        methods = ['quantization', 'pruning', 'both']
    
    results = {}
    
    for method in methods:
        print(f"\n{'='*60}")
        print(f"Method: {method.upper()}")
        print('='*60)
        
        # Apply compression
        compressed_model, metrics = compress_model(
            model=model,
            test_loader=test_loader,
            device=device,
            method=method,
            prune_amount=args.prune_amount
        )
        
        # Save compressed model
        model_save_path = os.path.join(save_dir, f'compressed_model_{method}.pth')
        torch.save(compressed_model.state_dict(), model_save_path)
        print(f"\nSaved: {model_save_path}")
        
        # Store results
        results[method] = metrics
        
        # Print metrics
        print(f"\nResults for {method}:")
        print(f"  Accuracy: {metrics['accuracy']:.2f}%")
        print(f"  Model size: {metrics['model_size_mb']:.2f} MB")
        print(f"  Size reduction: {metrics['size_reduction_percent']:.2f}%")
        print(f"  Inference time: {metrics['inference_time_ms']:.2f} ms")
        if 'speedup' in metrics:
            print(f"  Speedup: {metrics['speedup']:.2f}x")
    
    # Save results
    results_file = os.path.join(save_dir, 'compression_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\n\nResults saved to: {results_file}")
    
    # Print summary
    print("\n" + "="*80)
    print("Compression Complete!")
    print("="*80)
    print("\nSummary:")
    for method, metrics in results.items():
        print(f"\n{method.upper()}:")
        print(f"  Accuracy: {metrics['accuracy']:.2f}%")
        print(f"  Size: {metrics['model_size_mb']:.2f} MB (↓{metrics['size_reduction_percent']:.1f}%)")
        print(f"  Inference: {metrics['inference_time_ms']:.2f} ms")


if __name__ == '__main__':
    main()
