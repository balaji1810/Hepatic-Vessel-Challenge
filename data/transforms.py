"""
Data augmentation and preprocessing transforms for 3D medical images.
Includes CT-specific preprocessing and augmentation strategies.
"""

import numpy as np
import torch
from monai.transforms.compose import Compose
from monai.transforms.io.dictionary import  LoadImaged
from monai.transforms.utility.dictionary import EnsureChannelFirstd, EnsureTyped
from monai.transforms.post.dictionary import Activationsd, AsDiscreted
from monai.transforms.spatial.dictionary import Orientationd, Spacingd, RandFlipd, RandRotate90d, RandAffined
from monai.transforms.intensity.dictionary import ScaleIntensityRanged, RandScaleIntensityd, RandShiftIntensityd, RandGaussianNoised, RandGaussianSmoothd  
from monai.transforms.croppad.dictionary import ResizeWithPadOrCropd, CropForegroundd, RandCropByPosNegLabeld
from monai.transforms.transform import MapTransform


class ConvertToMultiChannelBasedOnBratsClassesd(MapTransform):
    """
    Convert labels to multi-channel format for multi-class segmentation.
    For Hepatic Vessel: 0=background, 1=vessel, 2=tumor
    """
    def __init__(self, keys, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
        
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            result = []
            # Background: label == 0
            result.append(d[key] == 0)
            # Vessel: label == 1
            result.append(d[key] == 1)
            # Tumor: label == 2
            result.append(d[key] == 2)
            d[key] = torch.stack(result, dim=0).float()
        return d


def get_train_transforms(config):
    """
    Get training transforms with CT-specific preprocessing and augmentation.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        MONAI Compose transform for training
    """
    data_config = config['data']
    aug_config = data_config['augmentation']
    
    transforms = [
        # Load NIfTI images
        LoadImaged(keys=["image", "label"]),
        
        # Ensure channel-first format [C, H, W, D]
        EnsureChannelFirstd(keys=["image", "label"]),
        
        # Standardize orientation to RAS (Right-Anterior-Superior)
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        
        # Resample to isotropic spacing
        Spacingd(
            keys=["image", "label"],
            pixdim=data_config['target_spacing'],
            mode=("bilinear", "nearest"),
        ),
        
        # CT-specific: Clip and normalize Hounsfield Units
        ScaleIntensityRanged(
            keys=["image"],
            a_min=data_config['hu_min'],
            a_max=data_config['hu_max'],
            b_min=0.0,
            b_max=1.0,
            clip=data_config['intensity_clip'],
        ),
        
        # Crop out background (zero-intensity regions)
        CropForegroundd(
            keys=["image", "label"],
            source_key="image",
            margin=10,
        ),
        
        # Extract random patches with positive/negative sampling
        # This handles class imbalance by oversampling positive regions
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=data_config['spatial_size'],
            pos=data_config['pos_neg_ratio'],
            neg=1,
            num_samples=data_config['num_samples_per_image'],
            image_key="image",
            image_threshold=0,
        ),
    ]
    
    # Add augmentation transforms if enabled
    if aug_config['enable']:
        transforms.extend([
            # Random flips
            RandFlipd(
                keys=["image", "label"],
                spatial_axis=[0, 1, 2],
                prob=aug_config['flip_prob'],
            ),
            
            # Random 90-degree rotations
            RandRotate90d(
                keys=["image", "label"],
                prob=0.2,
                max_k=3,
            ),
            
            # Random affine transformations (rotation, scaling)
            RandAffined(
                keys=["image", "label"],
                mode=("bilinear", "nearest"),
                prob=0.5,
                rotate_range=(
                    np.radians(aug_config['rotation_range']),
                    np.radians(aug_config['rotation_range']),
                    np.radians(aug_config['rotation_range'])
                ),
                scale_range=(
                    aug_config['scaling_range'],
                    aug_config['scaling_range'],
                    aug_config['scaling_range']
                ),
                padding_mode="border",
            ),
            
            # Intensity augmentations (CT-specific)
            RandScaleIntensityd(
                keys=["image"],
                factors=aug_config['intensity_scale'],
                prob=0.5,
            ),
            
            RandShiftIntensityd(
                keys=["image"],
                offsets=aug_config['intensity_shift'],
                prob=0.5,
            ),
            
            # Add Gaussian noise
            RandGaussianNoised(
                keys=["image"],
                prob=0.2,
                mean=0.0,
                std=0.01,
            ),
            
            # Gaussian smoothing (simulates different reconstruction kernels)
            RandGaussianSmoothd(
                keys=["image"],
                prob=0.2,
                sigma_x=(0.5, 1.5),
                sigma_y=(0.5, 1.5),
                sigma_z=(0.5, 1.5),
            ),
        ])
    
    # Convert to PyTorch tensors
    transforms.append(
        EnsureTyped(keys=["image", "label"], device=None, track_meta=False)
    )
    
    return Compose(transforms)


def get_val_transforms(config):
    """
    Get validation transforms (no augmentation, no random cropping).
    
    Args:
        config: Configuration dictionary
        
    Returns:
        MONAI Compose transform for validation
    """
    data_config = config['data']
    
    transforms = [
        # Load NIfTI images
        LoadImaged(keys=["image", "label"]),
        
        # Ensure channel-first format
        EnsureChannelFirstd(keys=["image", "label"]),
        
        # Standardize orientation
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        
        # Resample to isotropic spacing
        Spacingd(
            keys=["image", "label"],
            pixdim=data_config['target_spacing'],
            mode=("bilinear", "nearest"),
        ),
        
        # CT-specific: Clip and normalize Hounsfield Units
        ScaleIntensityRanged(
            keys=["image"],
            a_min=data_config['hu_min'],
            a_max=data_config['hu_max'],
            b_min=0.0,
            b_max=1.0,
            clip=data_config['intensity_clip'],
        ),
        
        # Crop out background
        CropForegroundd(
            keys=["image", "label"],
            source_key="image",
            margin=10,
        ),
        
        # FIXED: Use deterministic resize/crop for validation
        # Ensures consistent dimensions without batch issues
        ResizeWithPadOrCropd(
            keys=["image", "label"],
            spatial_size=data_config['spatial_size'],
            mode="constant",
        ),
        
        # Convert to PyTorch tensors
        EnsureTyped(keys=["image", "label"], device=None, track_meta=True)
    ]
    
    return Compose(transforms)


def get_test_transforms(config):
    """
    Get test transforms (inference on test set without labels).
    
    Args:
        config: Configuration dictionary
        
    Returns:
        MONAI Compose transform for testing
    """
    data_config = config['data']
    
    transforms = [
        # Load NIfTI images (only image, no label)
        LoadImaged(keys=["image"]),
        
        # Ensure channel-first format
        EnsureChannelFirstd(keys=["image"]),
        
        # Standardize orientation
        Orientationd(keys=["image"], axcodes="RAS"),
        
        # Resample to isotropic spacing
        Spacingd(
            keys=["image"],
            pixdim=data_config['target_spacing'],
            mode="bilinear",
        ),
        
        # CT-specific: Clip and normalize Hounsfield Units
        ScaleIntensityRanged(
            keys=["image"],
            a_min=data_config['hu_min'],
            a_max=data_config['hu_max'],
            b_min=0.0,
            b_max=1.0,
            clip=data_config['intensity_clip'],
        ),
        
        # Crop out background
        CropForegroundd(
            keys=["image"],
            source_key="image",
            margin=10,
        ),
        
        # Convert to PyTorch tensors
        EnsureTyped(keys=["image"], device=None, track_meta=True)
    ]
    
    return Compose(transforms)


def get_post_transforms(config):
    """
    Get post-processing transforms for model outputs.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        MONAI Compose transform for post-processing
    """
    transforms = [
        # Apply softmax activation
        Activationsd(keys="pred", softmax=True),
        
        # Convert to discrete labels (argmax)
        AsDiscreted(
            keys="pred",
            argmax=True,
        ),
    ]
    
    return Compose(transforms)
