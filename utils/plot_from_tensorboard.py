"""
Generate training curves from TensorBoard logs.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def read_tensorboard_logs(log_dir):
    """
    Read all scalar data from TensorBoard event files.
    
    Returns:
        Dictionary with keys as tag names and values as lists of (step, value) tuples
    """
    data = defaultdict(list)
    
    # Find all event files
    event_files = list(Path(log_dir).glob("events.out.tfevents.*"))
    print(f"Found {len(event_files)} event files")
    
    for event_file in sorted(event_files):
        print(f"Reading: {event_file.name}")
        try:
            ea = EventAccumulator(str(event_file))
            ea.Reload()
            
            # Get all scalar tags
            for tag in ea.Tags()['scalars']:
                events = ea.Scalars(tag)
                for event in events:
                    data[tag].append((event.step, event.value))
        except Exception as e:
            print(f"  Warning: Could not read {event_file.name}: {e}")
            continue
    
    # Sort by step and remove duplicates
    for tag in data:
        # Sort by step
        data[tag] = sorted(data[tag], key=lambda x: x[0])
        # Remove duplicates (keep last value for each step)
        seen_steps = {}
        for step, value in data[tag]:
            seen_steps[step] = value
        data[tag] = [(step, seen_steps[step]) for step in sorted(seen_steps.keys())]
    
    return data

def plot_tensorboard_data(data, save_path):
    """Plot training curves from TensorBoard data."""
    
    # Extract data for different metrics
    train_loss_data = data.get('Train/Loss', [])
    val_loss_data = data.get('Val/Loss', [])
    val_dice_mean = data.get('Val/dice_mean', [])
    val_dice_vessel = data.get('Val/dice_vessel', [])
    val_dice_tumor = data.get('Val/dice_tumor', [])
    learning_rate = data.get('Train/LR', [])
    
    print(f"\nAvailable metrics:")
    for tag in sorted(data.keys()):
        print(f"  {tag}: {len(data[tag])} data points")
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot Training Loss with smoothing
    if train_loss_data:
        step, values = zip(*train_loss_data)
        # Calculate moving average to smooth the noisy batch-level data
        window = min(100, len(values) // 50)  # Smooth over ~100 steps
        if window > 1:
            moving_avg = np.convolve(values, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(step, values, 'b-', alpha=0.2, label='Raw', linewidth=0.5)
            axes[0, 0].plot(step[window-1:], moving_avg, 'b-', linewidth=2, label=f'Smoothed ({window} steps)')
        else:
            axes[0, 0].plot(step, values, 'b-', label='Train Loss')
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
    
    # Plot Learning Rate
    if learning_rate:
        step, values = zip(*learning_rate)
        axes[0, 1].plot(step, values, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Learning Rate')
        axes[0, 1].set_title('Learning Rate Schedule')
        axes[0, 1].grid(True)
        axes[0, 1].set_yscale('log')
    
    # Plot Mean Dice Score
    if val_dice_mean:
        epoch, values = zip(*val_dice_mean)
        axes[0, 2].plot(epoch, values, 'r-', linewidth=2, label='Val Dice')
        axes[0, 2].set_xlabel('Epochs')
        axes[0, 2].set_ylabel('Dice Score')
        axes[0, 2].set_title('Mean Dice Score')
        axes[0, 2].legend()
        axes[0, 2].grid(True)
    
    # Plot Per-Class Dice
    if val_dice_vessel or val_dice_tumor:
        if val_dice_vessel:
            epoch, values = zip(*val_dice_vessel)
            axes[1, 0].plot(epoch, values, 'r-', linewidth=2, label='Vessel')
        if val_dice_tumor:
            epoch, values = zip(*val_dice_tumor)
            axes[1, 0].plot(epoch, values, 'r--', linewidth=2, label='Tumor')
        axes[1, 0].set_xlabel('Epochs')
        axes[1, 0].set_ylabel('Dice Score')
        axes[1, 0].set_title('Per-Class Dice Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # Plot loss by epoch (convert steps to epochs if possible)
    if val_loss_data:
        # Extract epochs from steps (each validation was at a specific epoch)
        epoch, values = zip(*val_loss_data)
        # Try to infer epochs from the pattern
        axes[1, 1].plot(epoch, values, 'r-', linewidth=2, marker='o', markersize=3)
        axes[1, 1].set_xlabel('Validation Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_title('Validation Loss')
        axes[1, 1].grid(True)
    
    # Plot Dice improvement over time
    if val_dice_mean:
        epoch, values = zip(*val_dice_mean)
        # Calculate moving average
        window = min(10, len(values) // 10)
        if window > 1:
            moving_avg = np.convolve(values, np.ones(window)/window, mode='valid')
            axes[1, 2].plot(epoch, values, 'r-', alpha=0.3, label='Raw')
            axes[1, 2].plot(epoch[window-1:], moving_avg, 'r-', linewidth=2, label=f'Moving Avg ({window})')
        else:
            axes[1, 2].plot(epoch, values, 'r-', linewidth=2, label='Val Dice')
        axes[1, 2].set_xlabel('epoch')
        axes[1, 2].set_ylabel('Dice Score')
        axes[1, 2].set_title('Dice Score with Smoothing')
        axes[1, 2].legend()
        axes[1, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")
    plt.close()

def main():
    runs_dir = Path("runs")
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    
    print("Reading TensorBoard logs from 'runs' directory...")
    data = read_tensorboard_logs(runs_dir)
    
    if not data:
        print("No data found in TensorBoard logs!")
        return
    
    print(f"\nTotal metrics found: {len(data)}")
    
    # Generate plots
    output_path = output_dir / "training_curves_from_tensorboard.png"
    plot_tensorboard_data(data, output_path)
    
    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    
    if 'Val/dice_mean' in data:
        dice_values = [v for _, v in data['Val/dice_mean']]
        print(f"Validation Dice Score:")
        print(f"  Best: {max(dice_values):.4f}")
        print(f"  Final: {dice_values[-1]:.4f}")
        print(f"  Mean: {np.mean(dice_values):.4f}")
        print(f"  Total validations: {len(dice_values)}")
    
    if 'Val/Loss' in data:
        loss_values = [v for _, v in data['Val/Loss']]
        print(f"\nValidation Loss:")
        print(f"  Best: {min(loss_values):.4f}")
        print(f"  Final: {loss_values[-1]:.4f}")
        print(f"  Mean: {np.mean(loss_values):.4f}")
    
    if 'Val/dice_vessel' in data and 'Val/dice_tumor' in data:
        vessel_values = [v for _, v in data['Val/dice_vessel']]
        tumor_values = [v for _, v in data['Val/dice_tumor']]
        print(f"\nPer-Class Dice Scores:")
        print(f"  Vessel - Best: {max(vessel_values):.4f}, Final: {vessel_values[-1]:.4f}")
        print(f"  Tumor  - Best: {max(tumor_values):.4f}, Final: {tumor_values[-1]:.4f}")

if __name__ == "__main__":
    main()
