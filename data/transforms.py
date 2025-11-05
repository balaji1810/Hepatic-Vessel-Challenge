from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, CropForegroundd, EnsureTyped, RandCropByPosNegLabeld,
    RandFlipd, RandRotate90d, RandAffined, RandScaleIntensityd, RandShiftIntensityd
)
import numpy as np


def get_train_transforms(config):
    data_config = config['data']
    
    transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=data_config['target_spacing'],
            mode=("bilinear", "nearest"),
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=data_config['hu_min'],
            a_max=data_config['hu_max'],
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
        CropForegroundd(
            keys=["image", "label"],
            source_key="image",
        ),
        EnsureTyped(keys=["image", "label"]),
    ]
    
    return Compose(transforms)


def get_val_transforms(config):
    data_config = config['data']
    
    transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(
            keys=["image", "label"],
            pixdim=data_config['target_spacing'],
            mode=("bilinear", "nearest"),
        ),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=data_config['hu_min'],
            a_max=data_config['hu_max'],
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
        CropForegroundd(
            keys=["image", "label"],
            source_key="image",
        ),
        EnsureTyped(keys=["image", "label"]),
    ]
    
    return Compose(transforms)
