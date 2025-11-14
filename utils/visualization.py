"""
Visualization utilities for medical image segmentation.
Includes 2D slice visualization, 3D rendering, and training curves.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import torch
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import nibabel as nib


class SegmentationVisualizer:
    """
    Visualize medical image segmentation results.
    """
    
    def __init__(self, class_names: List[str] = None, colors: List[str] = None):
        """
        Args:
            class_names: List of class names
            colors: List of colors for each class
        """
        if class_names is None:
            self.class_names = ["Background", "Vessel", "Tumor"]
        else:
            self.class_names = class_names
        
        if colors is None:
            self.colors = ['black', 'red', 'blue']
        else:
            self.colors = colors
        
        self.cmap = ListedColormap(self.colors)
    
    def plot_slice(
        self,
        image: np.ndarray,
        label: Optional[np.ndarray] = None,
        pred: Optional[np.ndarray] = None,
        slice_idx: Optional[int] = None,
        axis: int = 2,
        save_path: Optional[str] = None,
        title: str = None
    ):
        """
        Plot 2D slice with optional ground truth and prediction overlays.
        
        Args:
            image: 3D image array [D, H, W]
            label: 3D label array [D, H, W] (optional)
            pred: 3D prediction array [D, H, W] (optional)
            slice_idx: Slice index (if None, use middle slice)
            axis: Axis to slice along (0, 1, or 2)
            save_path: Path to save figure (if None, display)
            title: Figure title
        """
        # Get middle slice if not specified
        if slice_idx is None:
            slice_idx = image.shape[axis] // 2
        
        # Extract slices
        if axis == 0:
            img_slice = image[slice_idx, :, :]
            label_slice = label[slice_idx, :, :] if label is not None else None
            pred_slice = pred[slice_idx, :, :] if pred is not None else None
        elif axis == 1:
            img_slice = image[:, slice_idx, :]
            label_slice = label[:, slice_idx, :] if label is not None else None
            pred_slice = pred[:, slice_idx, :] if pred is not None else None
        else:  # axis == 2
            img_slice = image[:, :, slice_idx]
            label_slice = label[:, :, slice_idx] if label is not None else None
            pred_slice = pred[:, :, slice_idx] if pred is not None else None
        
        # Determine number of subplots
        n_plots = 1 + (label is not None) + (pred is not None)
        
        fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 6))
        if n_plots == 1:
            axes = [axes]
        
        # Plot image
        axes[0].imshow(img_slice.T, cmap='gray', origin='lower')
        axes[0].set_title("CT Image")
        axes[0].axis('off')
        
        plot_idx = 1
        
        # Plot ground truth
        if label is not None:
            axes[plot_idx].imshow(img_slice.T, cmap='gray', origin='lower', alpha=0.5)
            mask = np.ma.masked_where(label_slice.T == 0, label_slice.T)
            axes[plot_idx].imshow(mask, cmap=self.cmap, origin='lower', alpha=0.7, vmin=0, vmax=len(self.class_names)-1)
            axes[plot_idx].set_title("Ground Truth")
            axes[plot_idx].axis('off')
            plot_idx += 1
        
        # Plot prediction
        if pred is not None:
            axes[plot_idx].imshow(img_slice.T, cmap='gray', origin='lower', alpha=0.5)
            mask = np.ma.masked_where(pred_slice.T == 0, pred_slice.T)
            axes[plot_idx].imshow(mask, cmap=self.cmap, origin='lower', alpha=0.7, vmin=0, vmax=len(self.class_names)-1)
            axes[plot_idx].set_title("Prediction")
            axes[plot_idx].axis('off')
        
        # Add legend
        patches = [mpatches.Patch(color=self.colors[i], label=self.class_names[i]) 
                   for i in range(len(self.class_names))]
        fig.legend(handles=patches, loc='lower center', ncol=len(self.class_names), 
                   bbox_to_anchor=(0.5, -0.05))
        
        if title:
            fig.suptitle(title, fontsize=16)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_multi_slice(
        self,
        image: np.ndarray,
        label: Optional[np.ndarray] = None,
        pred: Optional[np.ndarray] = None,
        num_slices: int = 5,
        axis: int = 2,
        save_path: Optional[str] = None,
        title: str = None
    ):
        """
        Plot multiple slices in a grid.
        
        Args:
            image: 3D image array [D, H, W]
            label: 3D label array [D, H, W] (optional)
            pred: 3D prediction array [D, H, W] (optional)
            num_slices: Number of slices to display
            axis: Axis to slice along
            save_path: Path to save figure
            title: Figure title
        """
        # Get evenly spaced slice indices
        max_idx = image.shape[axis]
        slice_indices = np.linspace(max_idx // 4, 3 * max_idx // 4, num_slices, dtype=int)
        
        # Determine subplot layout
        n_cols = 3 if (label is not None and pred is not None) else 2
        
        fig, axes = plt.subplots(num_slices, n_cols, figsize=(5 * n_cols, 5 * num_slices))
        
        for i, slice_idx in enumerate(slice_indices):
            # Extract slices
            if axis == 0:
                img_slice = image[slice_idx, :, :]
                label_slice = label[slice_idx, :, :] if label is not None else None
                pred_slice = pred[slice_idx, :, :] if pred is not None else None
            elif axis == 1:
                img_slice = image[:, slice_idx, :]
                label_slice = label[:, slice_idx, :] if label is not None else None
                pred_slice = pred[:, slice_idx, :] if pred is not None else None
            else:
                img_slice = image[:, :, slice_idx]
                label_slice = label[:, :, slice_idx] if label is not None else None
                pred_slice = pred[:, :, slice_idx] if pred is not None else None
            
            # Plot image
            axes[i, 0].imshow(img_slice.T, cmap='gray', origin='lower')
            axes[i, 0].set_title(f"Slice {slice_idx}")
            axes[i, 0].axis('off')
            
            # Plot ground truth
            if label is not None:
                axes[i, 1].imshow(img_slice.T, cmap='gray', origin='lower', alpha=0.5)
                mask = np.ma.masked_where(label_slice.T == 0, label_slice.T)
                axes[i, 1].imshow(mask, cmap=self.cmap, origin='lower', alpha=0.7)
                if i == 0:
                    axes[i, 1].set_title("Ground Truth")
                axes[i, 1].axis('off')
            
            # Plot prediction
            if pred is not None:
                col_idx = 2 if label is not None else 1
                axes[i, col_idx].imshow(img_slice.T, cmap='gray', origin='lower', alpha=0.5)
                mask = np.ma.masked_where(pred_slice.T == 0, pred_slice.T)
                axes[i, col_idx].imshow(mask, cmap=self.cmap, origin='lower', alpha=0.7)
                if i == 0:
                    axes[i, col_idx].set_title("Prediction")
                axes[i, col_idx].axis('off')
        
        # Add legend
        patches = [mpatches.Patch(color=self.colors[i], label=self.class_names[i]) 
                   for i in range(len(self.class_names))]
        fig.legend(handles=patches, loc='lower center', ncol=len(self.class_names))
        
        if title:
            fig.suptitle(title, fontsize=16, y=1.0)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_3d_volume(
        self,
        volume: np.ndarray,
        threshold: float = 0.5,
        save_path: Optional[str] = None,
        title: str = None
    ):
        """
        Create 3D volume rendering (using matplotlib's 3D capabilities).
        
        Args:
            volume: 3D binary volume [D, H, W]
            threshold: Threshold for binary visualization
            save_path: Path to save figure
            title: Figure title
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Get coordinates of positive voxels
        coords = np.where(volume > threshold)
        
        # Downsample for visualization (otherwise too many points)
        step = max(1, len(coords[0]) // 10000)
        coords = [c[::step] for c in coords]
        
        # Plot
        ax.scatter(coords[0], coords[1], coords[2], c='red', marker='.', s=1, alpha=0.5)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        if title:
            ax.set_title(title)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_epochs: List[int],
    train_metrics: List[Dict[str, float]],
    val_metrics: List[Dict[str, float]],
    save_path: Optional[str] = None
):
    """
    Plot training and validation curves.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        val_epochs: List of epochs where validation was performed
        train_metrics: List of training metrics per epoch
        val_metrics: List of validation metrics per epoch
        save_path: Path to save figure
    """
    train_epochs = range(1, len(train_losses) + 1)
    
    # Use validation epochs if provided, otherwise assume same as train
    if not val_epochs:
        val_epochs = train_epochs
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot loss
    axes[0, 0].plot(train_epochs, train_losses, 'b-', label='Train Loss')
    axes[0, 0].plot(val_epochs, val_losses, 'r-', label='Val Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot mean Dice
    if val_metrics and 'dice_mean' in val_metrics[0]:
        val_dice = [m['dice_mean'] for m in val_metrics]
        if train_metrics and 'dice_mean' in train_metrics[0]:
            train_dice = [m['dice_mean'] for m in train_metrics]
            axes[0, 1].plot(train_epochs, train_dice, 'b-', label='Train Dice')
        axes[0, 1].plot(val_epochs, val_dice, 'r-', label='Val Dice')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Dice Score')
        axes[0, 1].set_title('Mean Dice Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
    
    # Plot per-class Dice
    if val_metrics and 'dice_vessel' in val_metrics[0]:
        val_vessel_dice = [m['dice_vessel'] for m in val_metrics]
        val_tumor_dice = [m['dice_tumor'] for m in val_metrics]
        
        if train_metrics and 'dice_vessel' in train_metrics[0]:
            train_vessel_dice = [m['dice_vessel'] for m in train_metrics]
            train_tumor_dice = [m['dice_tumor'] for m in train_metrics]
            axes[1, 0].plot(train_epochs, train_vessel_dice, 'b-', label='Train Vessel')
            axes[1, 0].plot(train_epochs, train_tumor_dice, 'b--', label='Train Tumor')
        
        axes[1, 0].plot(val_epochs, val_vessel_dice, 'r-', label='Val Vessel')
        axes[1, 0].plot(val_epochs, val_tumor_dice, 'r--', label='Val Tumor')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Dice Score')
        axes[1, 0].set_title('Per-Class Dice Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # Plot Hausdorff Distance
    if val_metrics and 'hd_mean' in val_metrics[0]:
        # Filter out infinite values and keep corresponding epochs
        val_hd = []
        valid_epochs = []
        for i, m in enumerate(val_metrics):
            if not np.isinf(m['hd_mean']):
                val_hd.append(m['hd_mean'])
                valid_epochs.append(val_epochs[i] if val_epochs else i + 1)
        
        if val_hd:  # Only plot if there are valid values
            axes[1, 1].plot(valid_epochs, val_hd, 'r-', label='Val HD')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Hausdorff Distance (mm)')
            axes[1, 1].set_title('Validation Hausdorff Distance')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def save_prediction_as_nifti(
    prediction: np.ndarray,
    reference_nifti_path: str,
    output_path: str
):
    """
    Save prediction as NIfTI file using reference for header information.
    
    Args:
        prediction: 3D prediction array
        reference_nifti_path: Path to reference NIfTI file (for header)
        output_path: Path to save prediction
    """
    # Load reference to get header and affine
    ref_nifti = nib.load(reference_nifti_path)
    
    # Create new NIfTI image
    pred_nifti = nib.Nifti1Image(prediction, ref_nifti.affine, ref_nifti.header)
    
    # Save
    nib.save(pred_nifti, output_path)
    print(f"Saved prediction to {output_path}")


if __name__ == "__main__":
    # Test visualizations
    print("Testing visualization utilities...")
    
    # Create dummy data
    D, H, W = 64, 64, 64
    image = np.random.randn(D, H, W) * 100 + 50
    label = np.zeros((D, H, W), dtype=np.uint8)
    label[20:40, 20:40, 20:40] = 1  # Vessel
    label[10:15, 10:15, 10:15] = 2  # Tumor
    
    pred = label.copy()
    pred[21:39, 21:39, 21:39] = 1  # Slightly different prediction
    
    # Test visualizer
    visualizer = SegmentationVisualizer()
    
    # Plot single slice
    visualizer.plot_slice(image, label, pred, slice_idx=32, title="Test Slice")
    
    print("Visualization tests passed!")
