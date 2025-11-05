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
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=data_config['spatial_size'],
            pos=2,
            neg=1,
            num_samples=2,
        ),
        RandFlipd(
            keys=["image", "label"],
            spatial_axis=[0, 1, 2],
            prob=0.5,
        ),
        RandRotate90d(
            keys=["image", "label"],
            prob=0.2,
            max_k=3,
        ),
        RandAffined(
            keys=["image", "label"],
            mode=("bilinear", "nearest"),
            prob=0.5,
            rotate_range=(np.radians(15), np.radians(15), np.radians(15)),
            scale_range=(0.1, 0.1, 0.1),
        ),
        RandScaleIntensityd(
            keys=["image"],
            factors=0.1,
            prob=0.5,
        ),
        RandShiftIntensityd(
            keys=["image"],
            offsets=0.1,
            prob=0.5,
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
