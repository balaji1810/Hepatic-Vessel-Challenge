import json
import glob
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
from monai.data import CacheDataset
from sklearn.model_selection import train_test_split


class HepaticVesselDataset:
    def __init__(self, config):
        self.config = config
        self.data_config = config['data']
        self.dataset_dir = Path(self.data_config['dataset_dir'])
        
        self.metadata = self._load_metadata()
        self.train_files, self.val_files = self._prepare_data_splits()
        
        print(f"Dataset loaded: {len(self.train_files)} training, {len(self.val_files)} validation samples")
        
    def _load_metadata(self):
        metadata_path = self.dataset_dir / "dataset.json"
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        print(f"Dataset: {metadata.get('name', 'Unknown')}")
        print(f"Task: {metadata.get('description', 'Unknown')}")
        
        return metadata
    
    def _prepare_data_splits(self):
        image_dir = self.dataset_dir / "imagesTr"
        label_dir = self.dataset_dir / "labelsTr"
        
        image_files = sorted(glob.glob(str(image_dir / "*.nii.gz")))
        
        data_dicts = []
        for img_path in image_files:
            img_name = Path(img_path).name
            label_path = label_dir / img_name
            
            if not label_path.exists():
                continue
            
            data_dicts.append({
                "image": str(img_path),
                "label": str(label_path),
                "name": img_name
            })
        
        train_ratio = self.data_config['train_val_split']
        random_seed = self.data_config['random_seed']
        
        train_files, val_files = train_test_split(
            data_dicts,
            train_size=train_ratio,
            random_state=random_seed
        )
        
        return train_files, val_files
    
    def get_train_loader(self, transforms):
        train_ds = CacheDataset(
            data=self.train_files,
            transform=transforms,
            cache_rate=0.5
        )
        
        train_loader = DataLoader(
            train_ds,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=0
        )
        
        return train_loader
    
    def get_val_loader(self, transforms):
        val_ds = CacheDataset(
            data=self.val_files,
            transform=transforms,
            cache_rate=1.0
        )
        
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=0
        )
        
        return val_loader
