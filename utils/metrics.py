import numpy as np
import torch


class MetricCalculator:
    def __init__(self, num_classes=3):
        self.num_classes = num_classes
    
    def dice_score(self, pred, target, smooth=1e-5):
        pred_np = pred.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        
        dice_scores = {}
        
        for c in range(1, self.num_classes):
            pred_c = pred_np[:, c].flatten()
            target_c = target_np[:, c].flatten()
            
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            
            if union == 0:
                dice = 1.0
            else:
                dice = (2.0 * intersection + smooth) / (union + smooth)
            
            dice_scores[f"dice_class_{c}"] = float(dice)
        
        dice_scores["dice_mean"] = float(np.mean(list(dice_scores.values())))
        
        return dice_scores
