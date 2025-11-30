"""
Inference script for Hepatic Vessel Segmentation.
Runs inference on new CT scans and saves predictions.
"""

import argparse
import yaml
from pathlib import Path
import numpy as np
import torch

from tqdm import tqdm

from monai.inferers.utils import sliding_window_inference
from monai.transforms.compose import Compose
from monai.transforms.post.array import AsDiscrete, Activations
import nibabel as nib

from models import create_unet3d
from data import get_test_transforms
from utils import SegmentationVisualizer, save_prediction_as_nifti


class Inferencer:
    """
    Inference engine for medical image segmentation.
    """
    
    def __init__(self, config, checkpoint_path):
        """
        Initialize inferencer.
        
        Args:
            config: Configuration dictionary
            checkpoint_path: Path to model checkpoint
        """
        self.config = config
        self.device = torch.device(f"cuda:{config['system']['gpu_id']}" if torch.cuda.is_available() else "cpu")
        
        print(f"Using device: {self.device}")
        
        # Initialize model
        self.model = create_unet3d(config).to(self.device)
        
        # Load checkpoint
        self.load_checkpoint(checkpoint_path)
        
        # Set model to eval mode
        self.model.eval()
        
        # Initialize visualizer
        self.visualizer = SegmentationVisualizer(
            class_names=config['data']['class_names']
        )
        
        # Post-processing transforms
        self.post_pred = Compose([
            Activations(softmax=True),
            AsDiscrete(argmax=True)
        ])
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded successfully (trained for {checkpoint['epoch']} epochs)")
    
    def predict(self, image_path, output_dir, save_visualization=True):
        """
        Run inference on a single image.
        
        Args:
            image_path: Path to input NIfTI image
            output_dir: Directory to save outputs
            save_visualization: Whether to save visualization
            
        Returns:
            Prediction array
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Prepare data
        data = {"image": str(image_path)}
        transforms = get_test_transforms(self.config)
        
        # Apply transforms
        transformed_data = transforms(data)
        image = transformed_data["image"].unsqueeze(0).to(self.device)
        
        print(f"Processing: {Path(image_path).name}")
        print(f"Image shape: {image.shape}")
        
        # Run inference
        with torch.no_grad():
            roi_size = self.config['inference']['sliding_window']['roi_size']
            overlap = self.config['inference']['sliding_window']['overlap']
            
            output = sliding_window_inference(
                image,
                roi_size,
                1,
                self.model,
                overlap=overlap
            )
            
            # Post-process
            pred_discrete = self.post_pred(output[0]).cpu().numpy()
        
        # Save prediction
        sample_name = Path(image_path).stem.replace('.nii', '')
        pred_path = output_dir / f"{sample_name}.nii.gz"
        save_prediction_as_nifti(pred_discrete, str(image_path), str(pred_path))
        
        # Calculate statistics
        unique, counts = np.unique(pred_discrete, return_counts=True)
        total_voxels = pred_discrete.size
        
        print(f"\nPrediction Statistics:")
        for label, count in zip(unique, counts):
            class_name = self.config['data']['class_names'][int(label)]
            percentage = (count / total_voxels) * 100
            print(f"  {class_name}: {count} voxels ({percentage:.2f}%)")
        
        # Save visualization
        if save_visualization:
            vis_path = output_dir / f"{sample_name}_visualization.png"
            
            # Load original image for visualization
            img_nib = nib.loadsave.load(image_path)
            img_data = img_nib.get_fdata()
            
            # Create multi-slice visualization
            self.visualizer.plot_multi_slice(
                img_data,
                pred=pred_discrete,
                num_slices=5,
                title=f"Prediction: {sample_name}",
                save_path=str(vis_path)
            )
            print(f"Visualization saved to {vis_path}")
        
        return pred_discrete
    
    def predict_batch(self, image_dir, output_dir, pattern="*.nii.gz", save_visualization=True):
        """
        Run inference on all images in a directory.
        
        Args:
            image_dir: Directory containing input images
            output_dir: Directory to save outputs
            pattern: File pattern to match
            save_visualization: Whether to save visualizations
        """
        image_dir = Path(image_dir)
        image_paths = sorted(image_dir.glob(pattern))
        
        if len(image_paths) == 0:
            print(f"No images found in {image_dir} matching pattern {pattern}")
            return
        
        print(f"Found {len(image_paths)} images to process")
        
        for image_path in tqdm(image_paths, desc="Processing images"):
            try:
                self.predict(image_path, output_dir, save_visualization)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue
        
        print(f"\nInference completed! Results saved to {output_dir}")


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Run Inference on Hepatic Vessel CT Scans')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, 
                        help='Path to input image or directory')
    parser.add_argument('--output', type=str, required=True, 
                        help='Path to output directory')
    parser.add_argument('--no-vis', action='store_true', 
                        help='Do not save visualizations')
    parser.add_argument('--pattern', type=str, default='*.nii.gz',
                        help='File pattern for batch processing')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create inferencer
    inferencer = Inferencer(config, args.checkpoint)
    
    # Check if input is file or directory
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single file inference
        inferencer.predict(
            args.input,
            args.output,
            save_visualization=not args.no_vis
        )
    elif input_path.is_dir():
        # Batch inference
        inferencer.predict_batch(
            args.input,
            args.output,
            pattern=args.pattern,
            save_visualization=not args.no_vis
        )
    else:
        print(f"Error: {args.input} is not a valid file or directory")


if __name__ == "__main__":
    main()
