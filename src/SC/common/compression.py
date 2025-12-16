# Model compression utilities - Quantization and Pruning

import torch
import torch.nn as nn
import torch.quantization as quantization
import torch.nn.utils.prune as prune
import os
import time
import copy
from tqdm import tqdm


def measure_model_size(model):
    """Calculate model size in MB"""
    torch.save(model.state_dict(), "temp.pth")
    size_mb = os.path.getsize("temp.pth") / (1024 * 1024)
    os.remove("temp.pth")
    return size_mb


def measure_inference_time(model, data_loader, device, num_batches=50):
    """Measure average inference time per batch"""
    model.eval()
    times = []
    
    with torch.no_grad():
        for i, (inputs, _) in enumerate(data_loader):
            if i >= num_batches:
                break
            inputs = inputs.to(device)
            
            start = time.time()
            _ = model(inputs)
            torch.cuda.synchronize() if device.type == 'cuda' else None
            times.append(time.time() - start)
    
    return sum(times) / len(times) * 1000


def evaluate_accuracy(model, data_loader, device):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc="Evaluating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return 100. * correct / total


def apply_dynamic_quantization(model):
    """Apply dynamic quantization (post-training, no calibration needed)"""
    quantized_model = quantization.quantize_dynamic(
        model,
        {nn.Linear},  # Only quantize Linear layers
        dtype=torch.qint8
    )
    return quantized_model


def apply_static_quantization(model, train_loader, device):
    """Apply static quantization (requires calibration)"""
    
    model.eval()
    model.qconfig = quantization.get_default_qconfig('fbgemm')
    quantization.prepare(model, inplace=True)
    
    # Calibration
    print("Calibrating quantization...")
    with torch.no_grad():
        for i, (inputs, _) in enumerate(tqdm(train_loader, desc="Calibration")):
            if i >= 100:  # Use 100 batches for calibration
                break
            inputs = inputs.to(device)
            model(inputs)
    
    # Convert to quantized model
    quantization.convert(model, inplace=True)
    
    return model


def apply_pruning(model, amount=0.3):
    """Apply unstructured magnitude pruning and make it permanent"""
    
    # Apply pruning to all Conv2d and Linear layers
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name='weight', amount=amount)
            # Make pruning permanent immediately
            prune.remove(module, 'weight')
    
    return model


def remove_pruning_reparametrization(model):
    """Make pruning permanent by removing reparametrization"""
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if hasattr(module, 'weight_orig'):
                prune.remove(module, 'weight')
    return model


def calculate_sparsity(model):
    """Calculate overall model sparsity"""
    zero_params = 0
    total_params = 0
    
    for param in model.parameters():
        zero_params += torch.sum(param == 0).item()
        total_params += param.numel()
    
    return 100. * zero_params / total_params


def compress_model(model, train_loader, test_loader, device, method='quantization', prune_amount=0.3):

    print(f"\n{'='*60}")
    print(f"Compression Method: {method.upper()}")
    print(f"{'='*60}\n")
    
    # Original model metrics
    original_size = measure_model_size(model)
    original_time = measure_inference_time(model, test_loader, device)
    original_acc = evaluate_accuracy(model, test_loader, device)
    
    print(f"Original Model:")
    print(f"  Size: {original_size:.2f} MB")
    print(f"  Inference Time: {original_time:.2f} ms/batch")
    print(f"  Accuracy: {original_acc:.2f}%")
    print()
    
    compressed_model = copy.deepcopy(model)
    
    # Apply compression
    if method == 'quantization':
        print("Applying dynamic quantization...")
        compressed_model = apply_dynamic_quantization(compressed_model)
        
    elif method == 'pruning':
        print(f"Applying pruning (amount={prune_amount})...")
        compressed_model = apply_pruning(compressed_model, amount=prune_amount)
        sparsity = calculate_sparsity(compressed_model)
        print(f"Model sparsity after pruning: {sparsity:.2f}%")
        
    elif method == 'both':
        print(f"Applying pruning (amount={prune_amount})...")
        compressed_model = apply_pruning(compressed_model, amount=prune_amount)
        sparsity = calculate_sparsity(compressed_model)
        print(f"Model sparsity after pruning: {sparsity:.2f}%")
        
        print("Applying quantization...")
        compressed_model = apply_dynamic_quantization(compressed_model)
    
    # Compressed model metrics
    compressed_size = measure_model_size(compressed_model)
    compressed_time = measure_inference_time(compressed_model, test_loader, device)
    compressed_acc = evaluate_accuracy(compressed_model, test_loader, device)
    
    print(f"\nCompressed Model:")
    print(f"  Size: {compressed_size:.2f} MB")
    print(f"  Inference Time: {compressed_time:.2f} ms/batch")
    print(f"  Accuracy: {compressed_acc:.2f}%")
    print()
    
    # Calculate improvements
    size_reduction = (1 - compressed_size / original_size) * 100
    speedup = original_time / compressed_time
    acc_drop = original_acc - compressed_acc
    
    print(f"Compression Results:")
    print(f"  Size Reduction: {size_reduction:.1f}%")
    print(f"  Speedup: {speedup:.2f}x")
    print(f"  Accuracy Drop: {acc_drop:.2f}%")
    print(f"{'='*60}\n")
    
    metrics = {
        'original_size_mb': original_size,
        'original_time_ms': original_time,
        'original_accuracy': original_acc,
        'compressed_size_mb': compressed_size,
        'compressed_time_ms': compressed_time,
        'compressed_accuracy': compressed_acc,
        'size_reduction_percent': size_reduction,
        'speedup': speedup,
        'accuracy_drop': acc_drop,
        'method': method
    }
    
    if method in ['pruning', 'both']:
        metrics['sparsity'] = calculate_sparsity(compressed_model)
    
    return compressed_model, metrics
