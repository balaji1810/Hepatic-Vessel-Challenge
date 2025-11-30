"""
Evaluation script for Hepatic Vessel Segmentation.
Evaluates trained model on validation or test set with comprehensive metrics.
"""

import argparse
import yaml
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from monai.inferers.utils import sliding_window_inference
from monai.data.dataloader import DataLoader
from monai.data.dataset import Dataset
from monai.transforms.compose import Compose
from monai.transforms.post.array import AsDiscrete, Activations

from models import create_unet3d
from data import get_val_transforms, HepaticVesselDataset
from utils import MetricCalculator, SegmentationVisualizer, save_prediction_as_nifti


class Evaluator:
    """
    Evaluator for medical image segmentation models.
    """
    
    def __init__(self, config, checkpoint_path):
        """
        Initialize evaluator.
        
        Args:
            config: Configuration dictionary
            checkpoint_path: Path to model checkpoint
        """
        self.config = config
        self.device = torch.device(f"cuda:{config['system']['gpu_id']}" if torch.cuda.is_available() else "cpu")
        
        print(f"Using device: {self.device}")
        
        # Create output directory
        self.output_dir = Path(config['logging']['output_dir']) / "evaluation"
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Initialize model
        self.model = create_unet3d(config).to(self.device)
        
        # Load checkpoint
        self.load_checkpoint(checkpoint_path)
        
        # Set model to eval mode
        self.model.eval()
        
        # Initialize metric calculator
        self.metric_calculator = MetricCalculator(
            include_background=config['training']['loss']['include_background'],
            num_classes=config['model']['out_channels']
        )
        
        # Initialize visualizer
        self.visualizer = SegmentationVisualizer(
            class_names=config['data']['class_names']
        )
        
        # Post-processing transforms
        self.post_pred = Compose([
            Activations(softmax=True),
            AsDiscrete(argmax=True, to_onehot=config['model']['out_channels'])
        ])
        self.post_label = Compose([
            AsDiscrete(to_onehot=config['model']['out_channels'])
        ])
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from epoch {checkpoint['epoch']}")
        print(f"Best metric: {checkpoint['best_metric']:.4f}")
    
    def evaluate(self, data_loader, save_predictions=True, save_visualizations=True):
        """
        Evaluate model on dataset.
        
        Args:
            data_loader: Data loader for evaluation
            save_predictions: Whether to save predictions as NIfTI files
            save_visualizations: Whether to save visualizations
            
        Returns:
            Dictionary with aggregated metrics
        """
        print("\nStarting evaluation...")
        
        all_metrics = []
        
        with torch.no_grad():
            for idx, batch_data in enumerate(tqdm(data_loader, desc="Evaluating")):
                inputs = batch_data["image"].to(self.device)
                labels = batch_data["label"].to(self.device)
                
                # Get sample name - try multiple possible keys
                sample_name = None
                ref_file = None
                try:
                    # Try image_meta_dict first
                    if "image_meta_dict" in batch_data:
                        filename = batch_data["image_meta_dict"]["filename_or_obj"]
                        # Handle both single file and list
                        if isinstance(filename, (list, tuple)):
                            filename = filename[0]
                        ref_file = filename
                        sample_name = Path(filename).stem
                    # Try direct filename key
                    elif "filename" in batch_data:
                        filename = batch_data["filename"]
                        if isinstance(filename, (list, tuple)):
                            filename = filename[0]
                        ref_file = filename
                        sample_name = Path(filename).stem
                    # Try accessing metadata from the tensor
                    elif hasattr(inputs, "meta") and "filename_or_obj" in inputs.meta:
                        filename = inputs.meta["filename_or_obj"]
                        if isinstance(filename, (list, tuple)):
                            filename = filename[0]
                        ref_file = filename
                        sample_name = Path(filename).stem
                except (KeyError, IndexError, TypeError):
                    pass
                
                # Fallback to index-based naming
                if sample_name is None:
                    sample_name = f"sample_{idx:03d}"
                
                # Sliding window inference
                roi_size = self.config['inference']['sliding_window']['roi_size']
                overlap = self.config['inference']['sliding_window']['overlap']
                
                outputs = sliding_window_inference(
                    inputs,
                    roi_size,
                    1,  # batch size for sliding window
                    self.model,
                    overlap=overlap
                )
                
                # Post-process
                output_onehot = self.post_pred(outputs[0].unsqueeze(0))
                label_onehot = self.post_label(labels[0].unsqueeze(0))
                
                # Convert to numpy for metrics and visualization
                # output_np = output_onehot[0].cpu().numpy()
                # label_np = label_onehot[0].cpu().numpy()
                image_np = inputs[0, 0].cpu().numpy()
                
                # Get discrete predictions
                pred_discrete = output_onehot[0].argmax(0).cpu().numpy()
                label_discrete = label_onehot[0].argmax(0).cpu().numpy()
                
                # Calculate metrics (need to convert labels to one-hot)
                import torch.nn.functional as F
                num_classes = self.config['model']['out_channels']
                labels_onehot = F.one_hot(labels[0].squeeze(0).long(), num_classes=num_classes)
                labels_onehot = labels_onehot.permute(3, 0, 1, 2).float()  # [C, D, H, W]
                
                metrics = self.metric_calculator.calculate_all_metrics(
                    outputs[0],
                    labels_onehot,
                    spacing=tuple(self.config['data']['target_spacing']),
                    hd_percentile=self.config['evaluation']['hausdorff_percentile'],
                    surface_tolerance=self.config['evaluation']['surface_dice_tolerance']
                )
                metrics['sample_name'] = sample_name
                all_metrics.append(metrics)
                
                # Print sample metrics
                print(f"\nSample: {sample_name}")
                print(f"  Dice Vessel: {metrics['dice_vessel']:.4f}")
                print(f"  Dice Tumor: {metrics['dice_tumor']:.4f}")
                print(f"  Dice Mean: {metrics['dice_mean']:.4f}")
                
                # Save predictions
                if save_predictions:
                    pred_path = self.output_dir / f"{sample_name}_prediction.nii.gz"
                    
                    if ref_file:
                        save_prediction_as_nifti(
                            pred_discrete,
                            ref_file,
                            str(pred_path)
                        )
                    else:
                        print(f"  Warning: Could not save prediction for {sample_name} (no reference file)")
                
                # Save visualizations
                if save_visualizations:
                    vis_path = self.output_dir / f"{sample_name}_visualization.png"
                    self.visualizer.plot_slice(
                        image_np,
                        label_discrete,
                        pred_discrete,
                        title=f"{sample_name} - Dice: {metrics['dice_mean']:.4f}",
                        save_path=str(vis_path)
                    )
        
        # Aggregate metrics
        print("\n" + "="*60)
        print("Evaluation Results:")
        print("="*60)
        
        aggregated_metrics = {}
        for key in all_metrics[0].keys():
            if key != 'sample_name':
                values = [m[key] for m in all_metrics if not np.isinf(m[key])]
                if values:
                    mean_val = np.mean(values)
                    std_val = np.std(values)
                    aggregated_metrics[f"{key}_mean"] = mean_val
                    aggregated_metrics[f"{key}_std"] = std_val
                    
                    print(f"{key}: {mean_val:.4f} ± {std_val:.4f}")
        
        # Save detailed results
        results_path = self.output_dir / "evaluation_results.txt"
        with open(results_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("Hepatic Vessel Segmentation - Evaluation Results\n")
            f.write("="*60 + "\n\n")
            
            # Per-sample results
            f.write("Per-Sample Results:\n")
            f.write("-"*60 + "\n")
            for m in all_metrics:
                f.write(f"\nSample: {m['sample_name']}\n")
                for key, value in m.items():
                    if key != 'sample_name':
                        f.write(f"  {key}: {value:.4f}\n")
            
            # Aggregated results
            f.write("\n" + "="*60 + "\n")
            f.write("Aggregated Results:\n")
            f.write("-"*60 + "\n")
            for key, value in aggregated_metrics.items():
                f.write(f"{key}: {value:.4f}\n")
        
        print(f"\nDetailed results saved to {results_path}")
        
        return aggregated_metrics


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate Hepatic Vessel Segmentation Model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'], 
                        help='Dataset split to evaluate on')
    parser.add_argument('--no-save-pred', action='store_true', help='Do not save predictions')
    parser.add_argument('--no-save-vis', action='store_true', help='Do not save visualizations')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create dataset and data loader
    print("Loading dataset...")
    dataset_manager = HepaticVesselDataset(config)
    transforms = get_val_transforms(config)
    
    if args.split == 'val':
        files = dataset_manager.val_files
    else:
        files = dataset_manager.train_files
    
    eval_dataset = Dataset(data=files, transform=transforms)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config['system']['num_workers'],
        pin_memory=config['system']['pin_memory']
    )
    
    print(f"Evaluating on {len(files)} samples from {args.split} set")
    
    # Create evaluator
    evaluator = Evaluator(config, args.checkpoint)
    
    # Run evaluation
    evaluator.evaluate(
        eval_loader,
        save_predictions=not args.no_save_pred,
        save_visualizations=not args.no_save_vis
    )


if __name__ == "__main__":
    main()
