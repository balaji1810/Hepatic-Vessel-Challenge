# Quick Start Guide - Hepatic Vessel Segmentation

## Installation (5 minutes)

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Verify installation:
```bash
python -c "import torch; import monai; print('PyTorch:', torch.__version__); print('MONAI:', monai.__version__); print('CUDA:', torch.cuda.is_available())"
```

## Training (2-3 days on GPU)

Start training:
```bash
python train.py --config config.yaml
```

Monitor progress:
```bash
tensorboard --logdir runs/
```

Resume from checkpoint:
```bash
python train.py --config config_gtx1050.yaml --resume checkpoints/checkpoint_epoch_408.pth
```

## Evaluation (10 minutes)

Evaluate on validation set:
```bash
python evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pth --split val
```

Results will be saved to `outputs/evaluation/`

## Inference (1 minute per scan)

Single image:
```bash
python inference.py --config config.yaml --checkpoint checkpoints/best_model.pth --input Task08_HepaticVessel/imagesTr/hepaticvessel_001.nii.gz --output outputs/predictions/
```

Batch processing:
```bash
python inference.py --config config.yaml --checkpoint checkpoints/best_model.pth --input Task08_HepaticVessel/imagesTs/ --output outputs/test_predictions/
```

## Testing with Jupyter Notebook (5 minutes)

1. Start Jupyter:
```bash
jupyter notebook
```

2. Open `test_model.ipynb`

3. Run all cells to:
   - Explore the dataset
   - Load the trained model
   - Run inference on a sample
   - Visualize results
   - Compute metrics

## Expected Results

After training for 300 epochs (~2-3 days):
- Mean Dice: 0.55-0.65
- Vessel Dice: 0.50-0.65
- Tumor Dice: 0.60-0.75

## Common Issues

### Out of Memory
- Reduce batch_size to 1 in config.yaml
- Reduce spatial_size to [80, 80, 80]

### Slow Training
- Enable mixed_precision: true
- Increase num_workers (but not on Windows)
- Use CacheDataset (already implemented)

### Poor Performance
- Train longer (500+ epochs)
- Increase pos_neg_ratio to 3.0
- Adjust class_weights

## Project Structure

```
.
├── config.yaml              # All hyperparameters
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
├── inference.py             # Inference script
├── test_model.ipynb         # Testing notebook
├── requirements.txt         # Dependencies
├── README.md                # Full documentation
├── data/                    # Data loading
├── models/                  # 3D U-Net
├── utils/                   # Losses, metrics, visualization
├── Task08_HepaticVessel/    # Dataset
├── checkpoints/             # Saved models
├── outputs/                 # Results
└── logs/                    # Training logs
```

## Quick Configuration Changes

Edit `config.yaml`:

**For faster training (lower quality):**
```yaml
training:
  batch_size: 4
  num_epochs: 100
data:
  spatial_size: [80, 80, 80]
```

**For better quality (slower):**
```yaml
training:
  batch_size: 1
  num_epochs: 500
data:
  spatial_size: [128, 128, 128]
  pos_neg_ratio: 3.0
```

## Getting Help

1. Check README.md for detailed documentation
2. Review config.yaml for all options
3. Explore test_model.ipynb for examples
4. See http://medicaldecathlon.com/ for challenge details
