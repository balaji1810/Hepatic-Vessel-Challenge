"""
Data loading and dataset management for Hepatic Vessel Segmentation.
Handles NIfTI format CT scans with proper train/val split.
"""
import json
import glob
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from torch.utils.data import Dataset, DataLoader
from monai.data import CacheDataset, DataLoader as MonaiDataLoader, Dataset as MonaiDataset
from sklearn.model_selection import train_test_split


class HepaticVesselDataset:
    """
    Dataset manager for Medical Segmentation Decathlon Task 8: Hepatic Vessel Segmentation.
    """
    
    def __init__(self, config):
        """
        Initialize dataset manager.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.data_config = config['data']
        self.dataset_dir = Path(self.data_config['dataset_dir'])
        
        # Load dataset.json metadata
        self.metadata = self._load_metadata()
        
        # Get file lists
        self.train_files, self.val_files = self._prepare_data_splits()
        
        print(f"Dataset loaded: {len(self.train_files)} training, {len(self.val_files)} validation samples")
        
    def _load_metadata(self) -> Dict:
        """Load dataset.json metadata file."""
        metadata_path = self.dataset_dir / "dataset.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Dataset metadata not found at {metadata_path}")
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        print(f"Dataset: {metadata.get('name', 'Unknown')}")
        print(f"Task: {metadata.get('description', 'Unknown')}")
        print(f"Modality: {metadata.get('modality', 'Unknown')}")
        print(f"Labels: {metadata.get('labels', {})}")
        
        return metadata
    
    def _prepare_data_splits(self) -> Tuple[List[Dict], List[Dict]]:
        """
        Prepare train/validation splits.
        
        Returns:
            Tuple of (train_files, val_files) lists
        """
        # Get all training images and labels
        image_dir = self.dataset_dir / "imagesTr"
        label_dir = self.dataset_dir / "labelsTr"
        
        # Find all .nii.gz files
        image_files = sorted(glob.glob(str(image_dir / "*.nii.gz")))
        
        if len(image_files) == 0:
            raise ValueError(f"No images found in {image_dir}")
        
        # Create data dictionaries
        data_dicts = []
        for img_path in image_files:
            # Get corresponding label file
            img_name = Path(img_path).name
            label_path = label_dir / img_name
            
            if not label_path.exists():
                print(f"Warning: Label not found for {img_name}, skipping...")
                continue
            
            data_dicts.append({
                "image": str(img_path),
                "label": str(label_path),
                "name": img_name
            })
        
        print(f"Found {len(data_dicts)} image-label pairs")
        
        # Split into train and validation
        train_ratio = self.data_config['train_val_split']
        random_seed = self.data_config['random_seed']
        
        # Check if pre-defined splits exist
        split_dir = Path("data_splits")
        train_list_path = split_dir / "train.txt"
        val_list_path = split_dir / "val.txt"
        
        if train_list_path.exists() and val_list_path.exists():
            # Load pre-defined splits
            with open(train_list_path, 'r') as f:
                train_names = [line.strip() for line in f if line.strip()]
            with open(val_list_path, 'r') as f:
                val_names = [line.strip() for line in f if line.strip()]
            
            train_files = [d for d in data_dicts if d['name'] in train_names]
            val_files = [d for d in data_dicts if d['name'] in val_names]
            
            print("Loaded pre-defined train/val splits")
        else:
            # Create new splits
            train_files, val_files = train_test_split(
                data_dicts,
                train_size=train_ratio,
                random_state=random_seed,
                shuffle=True
            )
            
            # Save splits for reproducibility
            split_dir.mkdir(exist_ok=True)
            with open(train_list_path, 'w') as f:
                for d in train_files:
                    f.write(f"{d['name']}\n")
            with open(val_list_path, 'w') as f:
                for d in val_files:
                    f.write(f"{d['name']}\n")
            
            print(f"Created new train/val splits (saved to {split_dir})")
        
        return train_files, val_files
    
    def get_train_loader(self, transforms):
        """
        Get training data loader with caching for faster training.
        
        Args:
            transforms: MONAI transforms for training
            
        Returns:
            DataLoader for training
        """
        # Use CacheDataset for faster data loading (caches preprocessed data)
        # ADJUSTED: cache_rate reduced for low RAM systems (8GB)
        train_ds = CacheDataset(
            data=self.train_files,
            transform=transforms,
            cache_rate=0.0,  # DISABLED caching to prevent OOM on 8GB RAM systems
            num_workers=self.config['system']['num_workers'],
        )
        
        train_loader = MonaiDataLoader(
            train_ds,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['system']['num_workers'],
            pin_memory=self.config['system']['pin_memory'],
        )
        
        return train_loader
    
    def get_val_loader(self, transforms):
        """
        Get validation data loader.
        
        Args:
            transforms: MONAI transforms for validation
            
        Returns:
            DataLoader for validation
        """
        val_ds = MonaiDataset(
            data=self.val_files,
            transform=transforms,
        )
        
        val_loader = MonaiDataLoader(
            val_ds,
            batch_size=self.config['training']['val_batch_size'],
            shuffle=False,
            num_workers=self.config['system']['num_workers'],
            pin_memory=self.config['system']['pin_memory'],
        )
        
        return val_loader
    
    def get_test_files(self) -> List[Dict]:
        """
        Get test files (without labels).
        
        Returns:
            List of test file dictionaries
        """
        test_dir = self.dataset_dir / "imagesTs"
        test_files = sorted(glob.glob(str(test_dir / "*.nii.gz")))
        
        test_dicts = [{"image": f, "name": Path(f).name} for f in test_files]
        
        print(f"Found {len(test_dicts)} test samples")
        
        return test_dicts
    
    def get_dataset_statistics(self) -> Dict:
        """
        Calculate dataset statistics (useful for understanding data distribution).
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            "num_train": len(self.train_files),
            "num_val": len(self.val_files),
            "modality": self.metadata.get("modality", {}),
            "labels": self.metadata.get("labels", {}),
        }
        
        return stats


def create_data_loaders(config, train_transforms, val_transforms):
    """
    Convenience function to create train and validation data loaders.
    
    Args:
        config: Configuration dictionary
        train_transforms: MONAI transforms for training
        val_transforms: MONAI transforms for validation
        
    Returns:
        Tuple of (train_loader, val_loader, dataset_manager)
    """
    dataset = HepaticVesselDataset(config)
    
    train_loader = dataset.get_train_loader(train_transforms)
    val_loader = dataset.get_val_loader(val_transforms)
    
    return train_loader, val_loader, dataset


def explore_sample(config, sample_idx=0):
    """
    Load and explore a single sample from the dataset.
    Useful for data exploration and debugging.
    
    Args:
        config: Configuration dictionary
        sample_idx: Index of sample to load
        
    Returns:
        Dictionary with image and label data
    """
    import nibabel as nib
    
    dataset = HepaticVesselDataset(config)
    sample = dataset.train_files[sample_idx]
    
    # Load image and label
    img_nib = nib.load(sample['image'])
    label_nib = nib.load(sample['label'])
    
    img_data = img_nib.get_fdata()
    label_data = label_nib.get_fdata()
    
    # Calculate statistics
    stats = {
        "name": sample['name'],
        "image_shape": img_data.shape,
        "label_shape": label_data.shape,
        "spacing": img_nib.header.get_zooms(),
        "image_range": (img_data.min(), img_data.max()),
        "unique_labels": np.unique(label_data),
        "vessel_ratio": (label_data == 1).sum() / label_data.size,
        "tumor_ratio": (label_data == 2).sum() / label_data.size,
        "background_ratio": (label_data == 0).sum() / label_data.size,
    }
    
    print(f"\nSample: {stats['name']}")
    print(f"Image shape: {stats['image_shape']}")
    print(f"Spacing: {stats['spacing']}")
    print(f"Image range: [{stats['image_range'][0]:.1f}, {stats['image_range'][1]:.1f}] HU")
    print(f"Unique labels: {stats['unique_labels']}")
    print(f"Background: {stats['background_ratio']*100:.2f}%")
    print(f"Vessel: {stats['vessel_ratio']*100:.2f}%")
    print(f"Tumor: {stats['tumor_ratio']*100:.2f}%")
    
    return {
        "image": img_data,
        "label": label_data,
        "stats": stats
    }
