import torch
import torch.nn as nn
import torch.optim as optim
import os
import json
import time
from datetime import datetime
from tqdm import tqdm


class TrainingLogger:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': [],
            'learning_rates': [],
            'epochs': [],
            'epoch_times': []
        }
        self.start_time = None
        self.best_acc = 0.0
        self.best_epoch = 0
        
    def start_training(self):
        self.start_time = time.time()
        
    def log_epoch(self, epoch, train_loss, train_acc, test_loss, test_acc, lr, epoch_time):
        self.history['epochs'].append(epoch)
        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_acc)
        self.history['test_loss'].append(test_loss)
        self.history['test_acc'].append(test_acc)
        self.history['learning_rates'].append(lr)
        self.history['epoch_times'].append(epoch_time)
        
        if test_acc > self.best_acc:
            self.best_acc = test_acc
            self.best_epoch = epoch
            
    def get_total_time(self):
        if self.start_time is None:
            return 0
        return time.time() - self.start_time
    
    def save_history(self, filename='training_history.json'):
        filepath = os.path.join(self.save_dir, filename)
        
        summary = {
            'best_test_acc': self.best_acc,
            'best_epoch': self.best_epoch,
            'total_epochs': len(self.history['epochs']),
            'total_time_seconds': self.get_total_time(),
            'final_train_acc': self.history['train_acc'][-1] if self.history['train_acc'] else 0,
            'final_test_acc': self.history['test_acc'][-1] if self.history['test_acc'] else 0,
        }
        
        data = {'summary': summary, 'history': self.history}
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        
        print(f"Training history saved: {filepath}")
        return filepath


def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, total_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{total_epochs}]")
    
    for inputs, labels in progress_bar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        progress_bar.set_postfix({
            'loss': f'{running_loss / len(train_loader):.3f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    return running_loss / len(train_loader), 100. * correct / total


def validate(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Validating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(test_loader), 100. * correct / total


def train_model(model, train_loader, test_loader, device, save_dir, epochs=100, lr=0.01, 
                early_stopping=True, patience=15, min_delta=0.0):
    """   
    Args:
        early_stopping: Enable early stopping to prevent overfitting
        patience: Number of epochs to wait for improvement before stopping
        min_delta: Minimum change in monitored value to qualify as improvement
    """
    
    logger = TrainingLogger(save_dir=save_dir)
    logger.start_training()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0.0
    best_loss = float('inf')
    epochs_no_improve = 0
    early_stop = False
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, epochs
        )
        
        # Validate
        test_loss, test_acc = validate(model, test_loader, criterion, device)
        
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log metrics
        logger.log_epoch(epoch, train_loss, train_acc, test_loss, test_acc, current_lr, epoch_time)
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}% - "
              f"LR: {current_lr:.6f} - Time: {epoch_time:.2f}s")
        
        # Early stopping
        if early_stopping:
            if test_loss < best_loss - min_delta:
                best_loss = test_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))
            print(f"  ✓ Best model saved (acc: {best_acc:.2f}%)")
        
        # Early stopping decision
        if early_stopping and epochs_no_improve >= patience:
            print(f"\n⚠️  Early stopping triggered!")
            print(f"   No improvement in validation loss for {patience} epochs")
            print(f"   Best test accuracy: {best_acc:.2f}%")
            print(f"   Stopping at epoch {epoch+1}/{epochs}")
            early_stop = True
            break
        
        if early_stopping and epochs_no_improve > 0:
            print(f"  ⏳ No improvement for {epochs_no_improve}/{patience} epochs")
        
        scheduler.step()
    
    # Save final model and history
    torch.save(model.state_dict(), os.path.join(save_dir, 'final_model.pth'))
    logger.save_history()
    
    print(f"\nTraining completed!")
    if early_stop:
        print(f"Stopped early at epoch {epoch+1}/{epochs}")
    print(f"Best test accuracy: {best_acc:.2f}%")
    print(f"Total time: {logger.get_total_time():.2f}s")
    
    return logger
