import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os


def get_cifar10_loaders(batch_size=128, num_workers=2, data_dir='./data'):
    
    # CIFAR-10 normalization: mean and std for RGB channels
    # These values are computed from the entire CIFAR-10 dataset
    mean = (0.4914, 0.4822, 0.4465)  # R, G, B channel means
    std = (0.2023, 0.1994, 0.2010)   # R, G, B channel standard deviations
    
    # Training transforms with data augmentation
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Download dataset if not exists
    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,  # Auto-download if not exists
        transform=train_transform
    )
    
    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,  # Auto-download if not exists
        transform=test_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


def get_cifar100_loaders(batch_size=128, num_workers=2, data_dir='./data'): 
    # CIFAR-100 normalization: mean and std for RGB channels
    mean = (0.5071, 0.4867, 0.4408)  # R, G, B channel means
    std = (0.2675, 0.2565, 0.2761)   # R, G, B channel standard deviations
    
    # Training transforms with data augmentation
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Test transforms without augmentation
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    train_dataset = datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )
    
    test_dataset = datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader
