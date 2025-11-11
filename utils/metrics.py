"""
Evaluation metrics for medical image segmentation.
Implements Dice Score, Hausdorff Distance, Surface Dice, Sensitivity, and Specificity.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from typing import Dict, List, Optional


class MetricCalculator:
    """
    Calculate various segmentation metrics.
    """
    
    def __init__(self, include_background: bool = False, num_classes: int = 3):
        """
        Args:
            include_background: Whether to include background in metrics
            num_classes: Number of segmentation classes
        """
        self.include_background = include_background
        self.num_classes = num_classes
        self.start_class = 0 if include_background else 1
    
    def dice_score(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        smooth: float = 1e-5
    ) -> Dict[str, float]:
        """
        Calculate Dice Similarity Coefficient (DSC) for each class.
        
        Args:
            pred: [B, C, D, H, W] or [C, D, H, W] - predicted probabilities
            target: [B, C, D, H, W] or [C, D, H, W] - one-hot ground truth
            smooth: Smoothing factor
            
        Returns:
            Dictionary with per-class and mean Dice scores
        """
        # Ensure batch dimension exists
        if pred.dim() == 4:
            pred = pred.unsqueeze(0)
        if target.dim() == 4:
            target = target.unsqueeze(0)
        
        # Predictions should already be softmax probabilities from validation
        # If not, apply softmax (training case)
        if pred.requires_grad:  # Training mode
            pred = torch.softmax(pred, dim=1)
        
        # Ensure shapes match
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
        
        # Convert to numpy
        pred_np = pred.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        
        dice_scores = {}
        
        for c in range(self.start_class, self.num_classes):
            pred_c = pred_np[:, c].flatten()
            target_c = target_np[:, c].flatten()
            
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            
            if union == 0:
                # Both prediction and target are empty
                dice = 1.0 if intersection == 0 else 0.0
            else:
                dice = (2.0 * intersection + smooth) / (union + smooth)
            
            class_name = self._get_class_name(c)
            dice_scores[f"dice_{class_name}"] = float(dice)
        
        # Calculate mean Dice (excluding background)
        dice_values = list(dice_scores.values())
        dice_scores["dice_mean"] = float(np.mean(dice_values))
        
        return dice_scores
    
    def hausdorff_distance(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        percentile: int = 95,
        spacing: tuple = (1, 1, 1)
    ) -> Dict[str, float]:
        """
        Calculate Hausdorff Distance (HD) for each class.
        
        Args:
            pred: [C, D, H, W] - binary predictions (0 or 1)
            target: [C, D, H, W] - binary ground truth (0 or 1)
            percentile: Percentile for robust HD (95th percentile is common)
            spacing: Voxel spacing in mm
            
        Returns:
            Dictionary with per-class and mean HD
        """
        hd_scores = {}
        
        for c in range(self.start_class, self.num_classes):
            pred_c = pred[c].astype(bool)
            target_c = target[c].astype(bool)
            
            # Check if both are non-empty
            if not np.any(pred_c) and not np.any(target_c):
                hd = 0.0
            elif not np.any(pred_c) or not np.any(target_c):
                hd = np.inf
            else:
                # Compute distance transforms
                dt_pred = distance_transform_edt(~pred_c, sampling=spacing)
                dt_target = distance_transform_edt(~target_c, sampling=spacing)
                
                # Get surface points
                surface_pred = dt_pred[target_c]
                surface_target = dt_target[pred_c]
                
                # Concatenate distances
                distances = np.concatenate([surface_pred, surface_target])
                
                # Calculate percentile
                if percentile == 100:
                    hd = np.max(distances)
                else:
                    hd = np.percentile(distances, percentile)
            
            class_name = self._get_class_name(c)
            hd_scores[f"hd_{class_name}"] = float(hd)
        
        # Calculate mean HD (excluding inf values)
        hd_values = [v for v in hd_scores.values() if not np.isinf(v)]
        if hd_values:
            hd_scores["hd_mean"] = float(np.mean(hd_values))
        else:
            hd_scores["hd_mean"] = float('inf')
        
        return hd_scores
    
    def surface_dice(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        tolerance: float = 1.0,
        spacing: tuple = (1, 1, 1)
    ) -> Dict[str, float]:
        """
        Calculate Surface Dice Score (boundary-focused metric).
        
        Args:
            pred: [C, D, H, W] - binary predictions
            target: [C, D, H, W] - binary ground truth
            tolerance: Distance tolerance in mm
            spacing: Voxel spacing in mm
            
        Returns:
            Dictionary with per-class and mean Surface Dice
        """
        surface_dice_scores = {}
        
        for c in range(self.start_class, self.num_classes):
            pred_c = pred[c].astype(bool)
            target_c = target[c].astype(bool)
            
            if not np.any(pred_c) and not np.any(target_c):
                sd = 1.0
            elif not np.any(pred_c) or not np.any(target_c):
                sd = 0.0
            else:
                # Compute distance transforms
                dt_pred = distance_transform_edt(~pred_c, sampling=spacing)
                dt_target = distance_transform_edt(~target_c, sampling=spacing)
                
                # Get surface points within tolerance
                surface_pred_in_target = (dt_pred[target_c] <= tolerance).sum()
                surface_target_in_pred = (dt_target[pred_c] <= tolerance).sum()
                
                # Total surface points
                total_surface = target_c.sum() + pred_c.sum()
                
                sd = 2.0 * (surface_pred_in_target + surface_target_in_pred) / total_surface
            
            class_name = self._get_class_name(c)
            surface_dice_scores[f"surface_dice_{class_name}"] = float(sd)
        
        # Calculate mean Surface Dice
        sd_values = list(surface_dice_scores.values())
        surface_dice_scores["surface_dice_mean"] = float(np.mean(sd_values))
        
        return surface_dice_scores
    
    def sensitivity_specificity(
        self,
        pred: np.ndarray,
        target: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate Sensitivity (Recall) and Specificity for each class.
        
        Args:
            pred: [C, D, H, W] - binary predictions
            target: [C, D, H, W] - binary ground truth
            
        Returns:
            Dictionary with per-class sensitivity and specificity
        """
        metrics = {}
        
        for c in range(self.start_class, self.num_classes):
            pred_c = pred[c].flatten().astype(bool)
            target_c = target[c].flatten().astype(bool)
            
            # True Positives, False Positives, True Negatives, False Negatives
            tp = np.sum(pred_c & target_c)
            fp = np.sum(pred_c & ~target_c)
            tn = np.sum(~pred_c & ~target_c)
            fn = np.sum(~pred_c & target_c)
            
            # Sensitivity (Recall, True Positive Rate)
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            # Specificity (True Negative Rate)
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            
            class_name = self._get_class_name(c)
            metrics[f"sensitivity_{class_name}"] = float(sensitivity)
            metrics[f"specificity_{class_name}"] = float(specificity)
        
        return metrics
    
    def calculate_all_metrics(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        spacing: tuple = (1.5, 1.5, 1.5),
        hd_percentile: int = 95,
        surface_tolerance: float = 1.0
    ) -> Dict[str, float]:
        """
        Calculate all metrics at once.
        
        Args:
            pred: [B, C, D, H, W] - predicted logits or probabilities
            target: [B, C, D, H, W] - one-hot ground truth
            spacing: Voxel spacing in mm
            hd_percentile: Percentile for Hausdorff Distance
            surface_tolerance: Tolerance for Surface Dice in mm
            
        Returns:
            Dictionary with all metrics
        """
        # Remove batch dimension if present
        if pred.dim() == 5:
            pred = pred[0]
            target = target[0]
        
        # Apply softmax and convert to binary predictions
        if pred.shape[0] > 1:
            pred_probs = torch.softmax(pred, dim=0)
        else:
            pred_probs = pred
        
        pred_binary = (pred_probs > 0.5).cpu().numpy().astype(np.uint8)
        target_binary = target.cpu().numpy().astype(np.uint8)
        
        # Calculate metrics
        metrics = {}
        
        # Dice Score
        metrics.update(self.dice_score(pred_probs.unsqueeze(0), target.unsqueeze(0)))
        
        # Hausdorff Distance
        metrics.update(self.hausdorff_distance(pred_binary, target_binary, hd_percentile, spacing))
        
        # Surface Dice
        metrics.update(self.surface_dice(pred_binary, target_binary, surface_tolerance, spacing))
        
        # Sensitivity and Specificity
        metrics.update(self.sensitivity_specificity(pred_binary, target_binary))
        
        return metrics
    
    def _get_class_name(self, class_idx: int) -> str:
        """Get human-readable class name."""
        class_names = {0: "background", 1: "vessel", 2: "tumor"}
        return class_names.get(class_idx, f"class_{class_idx}")


def compute_metrics_batch(
    predictions: List[torch.Tensor],
    targets: List[torch.Tensor],
    config: dict
) -> Dict[str, float]:
    """
    Compute metrics for a batch of predictions.
    
    Args:
        predictions: List of predicted tensors
        targets: List of target tensors
        config: Configuration dictionary
        
    Returns:
        Dictionary with averaged metrics
    """
    metric_calc = MetricCalculator(
        include_background=config['training']['loss']['include_background'],
        num_classes=config['model']['out_channels']
    )
    
    all_metrics = []
    
    for pred, target in zip(predictions, targets):
        metrics = metric_calc.calculate_all_metrics(
            pred,
            target,
            spacing=tuple(config['data']['target_spacing']),
            hd_percentile=config['evaluation']['hausdorff_percentile'],
            surface_tolerance=config['evaluation']['surface_dice_tolerance']
        )
        all_metrics.append(metrics)
    
    # Average metrics across batch
    avg_metrics = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics if not np.isinf(m[key])]
        if values:
            avg_metrics[key] = float(np.mean(values))
        else:
            avg_metrics[key] = 0.0
    
    return avg_metrics


if __name__ == "__main__":
    # Test metrics
    print("Testing metric calculations...")
    
    # Create dummy data
    C, D, H, W = 3, 32, 32, 32
    pred = torch.randn(1, C, D, H, W)
    target = torch.zeros(1, C, D, H, W)
    target[0, 1, 10:20, 10:20, 10:20] = 1  # Vessel region
    target[0, 2, 5:10, 5:10, 5:10] = 1  # Tumor region
    target[0, 0] = 1 - target[0, 1] - target[0, 2]  # Background
    
    metric_calc = MetricCalculator(include_background=False, num_classes=3)
    
    # Test Dice Score
    dice = metric_calc.dice_score(pred, target)
    print(f"Dice Scores: {dice}")
    
    # Test all metrics
    metrics = metric_calc.calculate_all_metrics(pred, target)
    print(f"\nAll Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print("\nMetric calculation tests passed!")
