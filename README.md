# Hepatic Vessel Segmentation - Medical Segmentation Decathlon Task 8

A complete deep learning pipeline for automated segmentation of hepatic vessels and liver tumors in portal venous phase CT scans. This implementation uses 3D U-Net with CT-specific preprocessing and handles the challenging task of segmenting thin tubular vessel structures with severe class imbalance.

## Overview

This project tackles Task 8 of the Medical Segmentation Decathlon: Hepatic Vessel Segmentation. The goal is to segment:
- Hepatic vessels (portal and hepatic veins)
- Liver tumors

from contrast-enhanced CT scans. This is one of the most challenging tasks in medical image segmentation due to:
- Thin tubular structures with complex 3D branching geometry
- Severe class imbalance (vessels occupy less than 5% of volume)
- Variable image quality and patient anatomy

## Features

- **CT-Specific Preprocessing**: Hounsfield Unit normalization, anisotropic spacing resampling, foreground cropping
- **Advanced 3D U-Net**: Residual connections, batch normalization, deep supervision
- **Class Imbalance Handling**: Stratified patch sampling, Dice+CE loss, class weighting
- **Comprehensive Metrics**: Dice score, Hausdorff distance, surface Dice, sensitivity, specificity
- **Production Ready**: Mixed precision training, checkpointing, early stopping, TensorBoard logging
- **Visualization Tools**: 2D slice overlays, multi-slice views, training curves

## Project Structure

```
hepatic-vessel-segmentation/
├── config.yaml                 # Configuration file
├── train.py                    # Training script
├── evaluate.py                 # Evaluation script
├── inference.py                # Inference script
├── requirements.txt            # Python dependencies
├── data/
│   ├── __init__.py
│   ├── dataloader.py          # Dataset and data loading
│   └── transforms.py          # Preprocessing and a
├── models/
│   ├── __init__.py
│   └── unet3d.py              # 3D U-Net architecture
├── utils/
│   ├── __init__.py
│   ├── losses.py              # Loss functions
│   ├── metrics.py             # Evaluation metrics
│   └── visualization.py       # Visualization utilities
├── Task08_HepaticVessel/      # Dataset directory
│   ├── dataset.json
│   ├── imagesTr/              # Training images
│   ├── labelsTr/              # Training labels
│   └── imagesTs/              # Test images
├── checkpoints/               # Model checkpoints
├── logs/                      # Training logs
├── outputs/                   # Predictions and 
└── data_splits/               # Train/val split files
```

## Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU with at least 12GB VRAM (recommended)
- 16GB RAM (minimum)
- if GPU < 12GB and RAM < 16GB use `config_gtx1050.yaml` as training configuration.

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify MONAI installation:
```bash
python -c "import monai; monai.config.print_config()"
```

## Dataset Preparation

The dataset should already be in the `Task08_HepaticVessel/` directory with the following structure:

```
Task08_HepaticVessel/
├── dataset.json
├── imagesTr/
│   ├── hepaticvessel_001.nii.gz
│   ├── hepaticvessel_002.nii.gz
│   └── ...
├── labelsTr/
│   ├── hepaticvessel_001.nii.gz
│   ├── hepaticvessel_002.nii.gz
│   └── ...
└── imagesTs/
    ├── hepaticvessel_304.nii.gz
    └── ...
```
Download the dataset [here](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task08_HepaticVessel.tar). \
Or download from [medicaldecathlon.com](http://medicaldecathlon.com/dataaws/) website if the above link doesn't work

**Label encoding:**
- 0: Background
- 1: Vessel (hepatic vessels)
- 2: Tumor (liver tumors)

**Data characteristics:**
- Modality: CT (Portal venous phase contrast-enhanced)
- Training samples: 303
- Test samples: 140
- Format: NIfTI (.nii.gz)
- Spacing: Anisotropic (varies by patient)

## Configuration

Edit `config.yaml` to customize training parameters:

### Key Configuration Sections

**Data Configuration:**
```yaml
data:
  target_spacing: [1.5, 1.5, 1.5]
  spatial_size: [96, 96, 96]        # Patch size for training
  hu_min: -100                       # HU window min
  hu_max: 400                        # HU window max
  pos_neg_ratio: 2.0                 # Positive/negative sampling
```

**Model Configuration:**
```yaml
model:
  in_channels: 1
  out_channels: 3
  features: [32, 64, 128, 256, 512]
  dropout: 0.2
  use_deep_supervision: true
  use_residual: true
```

**Training Configuration:**
```yaml
training:
  batch_size: 2
  num_epochs: 300
  learning_rate: 1e-4
  loss:
    type: "dice_ce"
    dice_weight: 0.5
    ce_weight: 0.5
```

## Usage

### 1. Training

Train the model from scratch:

```bash
python train.py --config config.yaml
```

Resume training from a checkpoint:

```bash
python train.py --config config.yaml --resume checkpoints/checkpoint_epoch_50.pth
```

**Training outputs:**
- Checkpoints saved to `checkpoints/`
- TensorBoard logs saved to `runs/`
- Training curves saved to `outputs/training_curves.png`

**Monitor training with TensorBoard:**
```bash
tensorboard --logdir runs/
```

### 2. Evaluation

Evaluate the trained model on validation set:

```bash
python evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pth --split val
```

**Evaluation outputs:**
- Predictions saved as NIfTI files in `outputs/evaluation/`
- Visualizations saved as PNG images
- Detailed metrics saved to `outputs/evaluation/evaluation_results.txt`

**Metrics computed:**
- Dice Similarity Coefficient (per class and mean)
- 95th percentile Hausdorff Distance
- Surface Dice
- Sensitivity and Specificity

### 3. Inference

Run inference on new CT scans:

**Single image:**
```bash
python inference.py --config config.yaml --checkpoint checkpoints/best_model.pth --input path/to/image.nii.gz --output outputs/predictions/
```

**Batch processing (directory):**
```bash
python inference.py --config config.yaml --checkpoint checkpoints/best_model.pth --input Task08_HepaticVessel/imagesTs/ --output outputs/test_predictions/
```

**Inference outputs:**
- Segmentation masks as NIfTI files
- Visualization images showing predictions overlaid on CT scans

## Training Tips

### Memory Optimization

If you encounter out-of-memory errors:

1. **Reduce batch size:**
   ```yaml
   training:
     batch_size: 1
   ```

2. **Reduce patch size:**
   ```yaml
   data:
     spatial_size: [80, 80, 80]
   ```

3. **Disable deep supervision:**
   ```yaml
   model:
     use_deep_supervision: false
   ```

4. **Use gradient accumulation:**
   ```yaml
   training:
     accumulation_steps: 2
   ```

### Improving Performance

1. **Increase training duration:**
   ```yaml
   training:
     num_epochs: 500
   ```

2. **Adjust class weights** (focus more on vessels):
   ```yaml
   training:
     loss:
       class_weights: [0.1, 0.5, 0.4]
   ```

3. **Increase positive sampling ratio:**
   ```yaml
   data:
     pos_neg_ratio: 3.0
   ```

4. **Enable test-time augmentation:**
   ```yaml
   inference:
     tta:
       enable: true
   ```

## Expected Results

Based on the Medical Segmentation Decathlon paper and state-of-the-art methods:

**Baseline Performance:**
- Mean Dice Score: 0.22-0.30
- Vessel Dice: 0.32-0.40
- Tumor Dice: 0.12-0.14

**State-of-the-Art Performance:**
- Mean Dice Score: 0.65-0.75
- Vessel Dice: 0.60-0.75
- Tumor Dice: 0.70-0.80

Note: Vessel segmentation is extremely challenging due to thin structures. Even achieving Dice > 0.55 for vessels is respectable.

## Common Issues and Solutions

### Issue: Training is very slow
**Solution:** 
- Use CacheDataset (already implemented)
- Reduce num_workers if using Windows
- Enable cudnn.benchmark in config

### Issue: Model not learning (loss not decreasing)
**Solution:**
- Check data preprocessing (visualize batches)
- Reduce learning rate
- Increase positive sampling ratio
- Verify labels are correctly loaded

### Issue: Good training Dice but poor validation Dice
**Solution:**
- Reduce data augmentation
- Add more regularization (dropout, weight decay)
- Increase dataset size or use cross-validation

### Issue: CUDA out of memory
**Solution:**
- Reduce batch size to 1
- Reduce patch size to [80, 80, 80]
- Disable deep supervision
- Use gradient accumulation

## Code Examples

### Data Exploration

```python
from data import explore_sample
import yaml

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Explore a sample
sample_data = explore_sample(config, sample_idx=0)
```

### Custom Training Loop

```python
from train import Trainer
import yaml

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Modify config programmatically
config['training']['batch_size'] = 4
config['training']['learning_rate'] = 2e-4

# Create and train
trainer = Trainer(config)
# ... (see train.py for full example)
```

## References

1. Simpson, Amber L., et al. ‘A Large Annotated Medical Image Dataset for the Development and Evaluation of Segmentation Algorithms’. arXiv [Cs.CV], 2019, [arxiv.org/abs/1902.09063](https://arxiv.org/abs/1902.09063).

2. Antonelli, Michela, et al. ‘The Medical Segmentation Decathlon’. Nature Communications, vol. 13, no. 1, Springer Science and Business Media LLC, July 2022, https://doi.org/10.1038/s41467-022-30695-9.

3. Ronneberger, Olaf, et al. ‘U-Net: Convolutional Networks for Biomedical Image Segmentation’. arXiv [Cs.CV], 2015, [arxiv.org/abs/1505.04597](https://arxiv.org/abs/1505.04597). arXiv.

4. Cardoso, M. Jorge, et al. ‘MONAI: An Open-Source Framework for Deep Learning in Healthcare’. arXiv [Cs.LG], 2022, [arxiv.org/abs/2211.02701](https://arxiv.org/abs/2211.02701). arXiv.
