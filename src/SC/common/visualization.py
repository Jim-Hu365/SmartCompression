import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import numpy as np


# Academic publication style
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)


def plot_training_curves(history_file, save_dir):
    """Generate training curves for academic reports"""
    
    with open(history_file, 'r') as f:
        data = json.load(f)
    
    history = data['history']
    summary = data['summary']
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = history['epochs']
    
    # 1. Training and Test Loss
    ax = axes[0, 0]
    ax.plot(epochs, history['train_loss'], label='Train Loss', linewidth=2, color='#2E86AB')
    ax.plot(epochs, history['test_loss'], label='Test Loss', linewidth=2, color='#A23B72')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training and Test Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Training and Test Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, history['train_acc'], label='Train Accuracy', linewidth=2, color='#2E86AB')
    ax.plot(epochs, history['test_acc'], label='Test Accuracy', linewidth=2, color='#A23B72')
    ax.axhline(y=summary['best_test_acc'], color='red', linestyle='--', 
               label=f"Best: {summary['best_test_acc']:.2f}%", linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Training and Test Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Learning Rate Schedule
    ax = axes[1, 0]
    ax.plot(epochs, history['learning_rates'], linewidth=2, color='#F18F01')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # 4. Epoch Time
    ax = axes[1, 1]
    ax.plot(epochs, history['epoch_times'], linewidth=2, color='#6A994E')
    ax.axhline(y=np.mean(history['epoch_times']), color='red', linestyle='--',
               label=f"Mean: {np.mean(history['epoch_times']):.2f}s", linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Time (seconds)')
    ax.set_title('Training Time per Epoch')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved: {output_path}")
    return output_path


def plot_comparison(histories, labels, save_dir, title="Model Comparison"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#6A994E', '#C73E1D']
    
    # Loss comparison
    ax = axes[0]
    for i, (hist, label) in enumerate(zip(histories, labels)):
        ax.plot(hist['epochs'], hist['test_loss'], 
                label=label, linewidth=2, color=colors[i % len(colors)])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Loss')
    ax.set_title('Test Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Accuracy
    ax = axes[1]
    for i, (hist, label) in enumerate(zip(histories, labels)):
        ax.plot(hist['epochs'], hist['test_acc'], 
                label=label, linewidth=2, color=colors[i % len(colors)])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Test Accuracy Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    output_path = os.path.join(save_dir, 'comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plot saved: {output_path}")
    return output_path


def create_summary_table(summaries, labels, save_dir):
    # Create formatted table data
    table_data = []
    for summary, label in zip(summaries, labels):
        table_data.append([
            label,
            f"{summary['best_test_acc']:.2f}",
            f"{summary['final_test_acc']:.2f}",
            f"{summary['total_time_seconds']/60:.1f}",
            str(summary['total_epochs'])
        ])
    
    fig, ax = plt.subplots(figsize=(10, len(table_data) * 0.5 + 1))
    ax.axis('tight')
    ax.axis('off')
    
    headers = ['Model', 'Best Acc (%)', 'Final Acc (%)', 'Time (min)', 'Epochs']
    table = ax.table(cellText=table_data, colLabels=headers, 
                     cellLoc='center', loc='center',
                     colWidths=[0.3, 0.15, 0.15, 0.15, 0.15])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#2E86AB')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(table_data) + 1):
        for j in range(len(headers)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#F0F0F0')
    
    output_path = os.path.join(save_dir, 'summary_table.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Summary table saved: {output_path}")
    return output_path
