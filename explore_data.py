"""
Data exploration script for Hepatic Vessel Segmentation.
Run this to explore the dataset before training.
"""

import argparse
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from data import explore_sample, HepaticVesselDataset
from utils import SegmentationVisualizer


def main():
    """Explore the dataset."""
    parser = argparse.ArgumentParser(description='Explore Hepatic Vessel Dataset')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--sample-idx', type=int, default=0, help='Sample index to visualize')
    parser.add_argument('--save-dir', type=str, default='outputs/exploration', help='Directory to save visualizations')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print("="*70)
    print("Hepatic Vessel Segmentation - Data Exploration")
    print("="*70)
    
    # Create output directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    # Load dataset
    print("\n1. Loading dataset...")
    dataset = HepaticVesselDataset(config)
    stats = dataset.get_dataset_statistics()
    
    print(f"\nDataset Statistics:")
    print(f"  Training samples: {stats['num_train']}")
    print(f"  Validation samples: {stats['num_val']}")
    print(f"  Modality: {stats['modality']}")
    print(f"  Classes: {stats['labels']}")
    
    # Explore a sample
    print(f"\n2. Exploring sample {args.sample_idx}...")
    sample_data = explore_sample(config, sample_idx=args.sample_idx)
    
    image = sample_data['image']
    label = sample_data['label']
    stats = sample_data['stats']
    
    # Create visualizer
    visualizer = SegmentationVisualizer(class_names=config['data']['class_names'])
    
    # Visualize single slice
    print("\n3. Creating visualizations...")
    vis_path = save_dir / f"sample_{args.sample_idx}_single_slice.png"
    visualizer.plot_slice(
        image,
        label,
        slice_idx=None,  # Middle slice
        title=f"Sample {args.sample_idx}: {stats['name']}",
        save_path=str(vis_path)
    )
    print(f"   Saved: {vis_path}")
    
    # Visualize multiple slices
    vis_path = save_dir / f"sample_{args.sample_idx}_multi_slice.png"
    visualizer.plot_multi_slice(
        image,
        label,
        num_slices=6,
        title=f"Sample {args.sample_idx}: {stats['name']}",
        save_path=str(vis_path)
    )
    print(f"   Saved: {vis_path}")
    
    # Plot intensity histogram
    print("\n4. Analyzing intensity distribution...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Full intensity range
    axes[0].hist(image.flatten(), bins=100, alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Intensity (HU)', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Intensity Distribution (Full Range)', fontsize=14)
    axes[0].grid(alpha=0.3)
    
    # CT window range
    hu_min = config['data']['hu_min']
    hu_max = config['data']['hu_max']
    windowed = np.clip(image, hu_min, hu_max)
    axes[1].hist(windowed.flatten(), bins=100, alpha=0.7, color='orange', edgecolor='black')
    axes[1].axvline(hu_min, color='red', linestyle='--', linewidth=2, label=f'HU min ({hu_min})')
    axes[1].axvline(hu_max, color='red', linestyle='--', linewidth=2, label=f'HU max ({hu_max})')
    axes[1].set_xlabel('Intensity (HU)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title(f'Intensity Distribution (Windowed: {hu_min} to {hu_max} HU)', fontsize=14)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    hist_path = save_dir / f"sample_{args.sample_idx}_intensity_histogram.png"
    plt.savefig(hist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {hist_path}")
    
    # Class distribution analysis
    print("\n5. Analyzing class distribution...")
    
    # Calculate distribution for first N samples
    n_samples = min(10, len(dataset.train_files))
    vessel_ratios = []
    tumor_ratios = []
    
    for i in range(n_samples):
        sample = explore_sample(config, sample_idx=i)
        vessel_ratios.append(sample['stats']['vessel_ratio'] * 100)
        tumor_ratios.append(sample['stats']['tumor_ratio'] * 100)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Vessel distribution
    axes[0].bar(range(n_samples), vessel_ratios, color='red', alpha=0.7, edgecolor='black')
    axes[0].axhline(np.mean(vessel_ratios), color='darkred', linestyle='--', linewidth=2, 
                    label=f'Mean: {np.mean(vessel_ratios):.2f}%')
    axes[0].set_xlabel('Sample Index', fontsize=12)
    axes[0].set_ylabel('Vessel Percentage (%)', fontsize=12)
    axes[0].set_title('Vessel Class Distribution Across Samples', fontsize=14)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Tumor distribution
    axes[1].bar(range(n_samples), tumor_ratios, color='blue', alpha=0.7, edgecolor='black')
    axes[1].axhline(np.mean(tumor_ratios), color='darkblue', linestyle='--', linewidth=2,
                    label=f'Mean: {np.mean(tumor_ratios):.2f}%')
    axes[1].set_xlabel('Sample Index', fontsize=12)
    axes[1].set_ylabel('Tumor Percentage (%)', fontsize=12)
    axes[1].set_title('Tumor Class Distribution Across Samples', fontsize=14)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    dist_path = save_dir / "class_distribution.png"
    plt.savefig(dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {dist_path}")
    
    # Summary
    print("\n" + "="*70)
    print("Exploration Summary:")
    print("="*70)
    print(f"Sample: {stats['name']}")
    print(f"Image dimensions: {stats['image_shape']}")
    print(f"Voxel spacing: {stats['spacing']}")
    print(f"Intensity range: [{stats['image_range'][0]:.1f}, {stats['image_range'][1]:.1f}] HU")
    print(f"\nClass distribution:")
    print(f"  Background: {stats['background_ratio']*100:.2f}%")
    print(f"  Vessel: {stats['vessel_ratio']*100:.2f}% (target)")
    print(f"  Tumor: {stats['tumor_ratio']*100:.2f}% (target)")
    print(f"\nAverage across {n_samples} samples:")
    print(f"  Vessel: {np.mean(vessel_ratios):.2f}% ± {np.std(vessel_ratios):.2f}%")
    print(f"  Tumor: {np.mean(tumor_ratios):.2f}% ± {np.std(tumor_ratios):.2f}%")
    print(f"\nVisualization saved to: {save_dir}/")
    print("\nKey Observations:")
    print("  - Severe class imbalance (vessels < 5% of volume)")
    print("  - Thin tubular structures require high spatial resolution")
    print("  - Anisotropic voxel spacing needs resampling")
    print("  - CT window [-100, 400] HU captures liver tissue")
    print("\nNext Steps:")
    print("  1. Review visualizations in outputs/exploration/")
    print("  2. Adjust config.yaml if needed")
    print("  3. Run: python train.py --config config.yaml")
    print("="*70)


if __name__ == "__main__":
    main()
