import torch
import os
import sys
import argparse
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from SC.common.models import get_model
from SC.common.data_loader import get_cifar10_loaders, get_cifar100_loaders
from SC.common.training import train_model
from SC.common.visualization import plot_training_curves


def setup_cpu_optimization():
    cpu_count = os.cpu_count()
    torch.set_num_threads(cpu_count)
    print(f"CPU optimization: using {cpu_count} threads")


def main():
    parser = argparse.ArgumentParser(description='Train neural networks on CIFAR datasets')
    
    # Model and dataset selection
    parser.add_argument('--model', type=str, default='mobilenetv2', 
                        choices=['mobilenetv2', 'resnet18'],
                        help='Model architecture (default: mobilenetv2)')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar100'],
                        help='Dataset to use (default: cifar10)')
    
    # Device configuration
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help='Device to use (default: auto)')
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='GPU ID to use (default: 0)')
    
    # Training hyperparameters
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size for training (default: 256)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='Learning rate (default: 0.1)')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers (default: 4)')
    
    # Early stopping
    parser.add_argument('--early-stopping', action='store_true', default=True,
                        help='Enable early stopping')
    parser.add_argument('--patience', type=int, default=15,
                        help='Patience for early stopping (default: 15)')
    
    # Paths
    parser.add_argument('--data-dir', type=str, default='../../data',
                        help='Data directory (default: ../../data)')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='Save directory (default: auto-generated)')
    
    args = parser.parse_args()
    
    # Print header
    print("="*80)
    print(f"Training {args.model.upper()} on {args.dataset.upper()}")
    print("="*80)
    
    # Setup device
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device(f'cuda:{args.gpu_id}')
            torch.cuda.set_device(args.gpu_id)
            print(f"\nDevice: {device}")
            print(f"Using GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
            print(f"Memory: {torch.cuda.get_device_properties(args.gpu_id).total_memory / 1024**3:.2f} GB")
            print(f"Total GPUs available: {torch.cuda.device_count()}")
        else:
            device = torch.device('cpu')
            print(f"\nDevice: {device}")
            print("CUDA not available, using CPU")
            setup_cpu_optimization()
    elif args.device == 'cpu':
        device = torch.device('cpu')
        print(f"\nDevice: {device}")
        setup_cpu_optimization()
    else:  # cuda
        if torch.cuda.is_available():
            device = torch.device(f'cuda:{args.gpu_id}')
            torch.cuda.set_device(args.gpu_id)
            print(f"\nDevice: {device}")
            print(f"Using GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
        else:
            print("Error: CUDA not available")
            return
    
    # Setup data directory
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), args.data_dir))
    
    # Setup save directory
    if args.save_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(
            os.path.dirname(__file__), 
            'results', 
            f'{args.model}_{args.dataset}_{timestamp}'
        )
    else:
        save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    
    # Print configuration
    print(f"\nConfiguration:")
    print(f"  Model: {args.model}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Workers: {args.num_workers}")
    print(f"  Early stopping: {args.early_stopping} (patience={args.patience})")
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
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Create model
    print(f"\nCreating {args.model} model...")
    model = get_model(args.model, num_classes=num_classes).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train model
    print("\n" + "="*80)
    print("Starting training...")
    print("="*80 + "\n")
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        save_dir=save_dir,
        early_stopping=args.early_stopping,
        patience=args.patience
    )
    
    # Plot results
    print("\nGenerating visualizations...")
    plot_training_curves(history, save_dir)
    
    # Print final statistics
    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"\nBest test accuracy: {history['summary']['best_test_acc']:.2f}%")
    print(f"Best epoch: {history['summary']['best_epoch']}")
    print(f"Total epochs: {history['summary']['total_epochs']}")
    print(f"Total time: {history['summary']['total_time_seconds']:.2f}s")
    print(f"\nResults saved to: {save_dir}")
    print(f"  - best_model.pth")
    print(f"  - final_model.pth")
    print(f"  - training_history.json")
    print(f"  - training_curves.png")


if __name__ == '__main__':
    main()
