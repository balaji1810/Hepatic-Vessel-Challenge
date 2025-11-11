"""
Loss functions for medical image segmentation.
Implements Dice Loss, Focal Loss, and combined losses for handling class imbalance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for multi-class segmentation.
    Dice coefficient is commonly used in medical image segmentation.
    
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    Loss = 1 - Dice
    """
    
    def __init__(
        self,
        include_background: bool = False,
        softmax: bool = True,
        smooth: float = 1e-5,
        reduction: str = "mean"
    ):
        super().__init__()
        self.include_background = include_background
        self.softmax = softmax
        self.smooth = smooth
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, C, D, H, W] - predicted logits
            target: [B, C, D, H, W] - one-hot encoded ground truth OR
                    [B, 1, D, H, W] - class indices
                    
        Returns:
            Dice loss
        """
        # Apply softmax if needed
        if self.softmax:
            pred = torch.softmax(pred, dim=1)
        
        # Convert target to one-hot if necessary
        if target.shape[1] == 1:
            # Target is class indices [B, 1, D, H, W]
            num_classes = pred.shape[1]
            target = F.one_hot(
                target.squeeze(1).long(), num_classes=num_classes
            ).permute(0, 4, 1, 2, 3).float()
        
        # Determine which classes to include
        if not self.include_background:
            # Skip background class (index 0)
            pred = pred[:, 1:]
            target = target[:, 1:]
        
        # Flatten spatial dimensions
        pred = pred.flatten(2)  # [B, C, D*H*W]
        target = target.flatten(2)
        
        # Calculate Dice coefficient
        intersection = (pred * target).sum(dim=2)  # [B, C]
        union = pred.sum(dim=2) + target.sum(dim=2)  # [B, C]
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        # Dice loss
        loss = 1.0 - dice
        
        # Reduction
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Focuses training on hard examples.
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """
    
    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean"
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, C, D, H, W] - predicted logits
            target: [B, D, H, W] - class indices OR [B, 1, D, H, W]
            
        Returns:
            Focal loss
        """
        # Flatten spatial dimensions
        B, C = pred.shape[:2]
        pred = pred.permute(0, 2, 3, 4, 1).reshape(-1, C)  # [B*D*H*W, C]
        
        if target.dim() == 5:
            target = target.squeeze(1)
        target = target.reshape(-1).long()  # [B*D*H*W]
        
        # Calculate cross-entropy
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        
        # Get probability of true class
        p = torch.softmax(pred, dim=1)
        p_t = p.gather(1, target.unsqueeze(1)).squeeze(1)
        
        # Calculate focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply alpha if provided
        if self.alpha is not None:
            if self.alpha.device != pred.device:
                self.alpha = self.alpha.to(pred.device)
            alpha_t = self.alpha.gather(0, target)
            focal_weight = alpha_t * focal_weight
        
        # Focal loss
        loss = focal_weight * ce_loss
        
        # Reduction
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class DiceCELoss(nn.Module):
    """
    Combined Dice + Cross-Entropy Loss.
    Balances region-based (Dice) and pixel-based (CE) losses.
    """
    
    def __init__(
        self,
        dice_weight: float = 0.5,
        ce_weight: float = 0.5,
        include_background: bool = False,
        class_weights: torch.Tensor | None = None,
        smooth: float = 1e-5
    ):
        super().__init__()
        
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        
        self.dice_loss = DiceLoss(
            include_background=include_background,
            softmax=True,
            smooth=smooth
        )
        
        # Cross-entropy loss
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, C, D, H, W] - predicted logits
            target: [B, 1, D, H, W] - class indices
            
        Returns:
            Combined loss
        """
        # Dice loss (expects one-hot target)
        dice = self.dice_loss(pred, target)
        
        # CE loss (expects class indices)
        target_ce = target.squeeze(1).long()
        ce = self.ce_loss(pred, target_ce)
        
        # Combined loss
        loss = self.dice_weight * dice + self.ce_weight * ce
        
        return loss


class FocalDiceLoss(nn.Module):
    """
    Combined Focal + Dice Loss.
    Focuses on hard examples while maintaining region overlap.
    """
    
    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        include_background: bool = False,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        smooth: float = 1e-5
    ):
        super().__init__()
        
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        
        self.dice_loss = DiceLoss(
            include_background=include_background,
            softmax=True,
            smooth=smooth
        )
        
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: [B, C, D, H, W] - predicted logits
            target: [B, 1, D, H, W] - class indices
            
        Returns:
            Combined loss
        """
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        
        loss = self.dice_weight * dice + self.focal_weight * focal
        
        return loss


def create_loss_function(config):
    """
    Factory function to create loss function from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Loss function
    """
    loss_config = config['training']['loss']
    loss_type = loss_config['type']
    
    # Convert string values to proper types
    smooth = float(loss_config['smooth'])
    include_background = bool(loss_config['include_background'])
    
    if loss_type == "dice":
        loss_fn = DiceLoss(
            include_background=include_background,
            smooth=smooth
        )
    elif loss_type == "dice_ce":
        class_weights = loss_config.get('class_weights', None)
        loss_fn = DiceCELoss(
            dice_weight=float(loss_config['dice_weight']),
            ce_weight=float(loss_config['ce_weight']),
            include_background=include_background,
            class_weights=class_weights,
            smooth=smooth
        )
    elif loss_type == "focal_dice":
        alpha = loss_config.get('class_weights', None)
        if alpha is not None:
            alpha = torch.tensor(alpha, dtype=torch.float32)
        loss_fn = FocalDiceLoss(
            dice_weight=float(loss_config['dice_weight']),
            focal_weight=float(loss_config.get('focal_weight', 0.5)),
            include_background=include_background,
            alpha=alpha,
            gamma=float(loss_config.get('gamma', 2.0)),
            smooth=smooth
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    print(f"Created loss function: {loss_type}")
    
    return loss_fn


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")
    
    # Create dummy data
    B, C, D, H, W = 2, 3, 32, 32, 32
    pred = torch.randn(B, C, D, H, W)
    target = torch.randint(0, C, (B, 1, D, H, W))
    
    # Test Dice Loss
    dice_loss = DiceLoss(include_background=False)
    loss = dice_loss(pred, target)
    print(f"Dice Loss: {loss.item():.4f}")
    
    # Test Focal Loss
    focal_loss = FocalLoss(gamma=2.0)
    loss = focal_loss(pred, target)
    print(f"Focal Loss: {loss.item():.4f}")
    
    # Test Dice + CE Loss
    dice_ce_loss = DiceCELoss(dice_weight=0.5, ce_weight=0.5)
    loss = dice_ce_loss(pred, target)
    print(f"Dice+CE Loss: {loss.item():.4f}")
    
    # Test Focal + Dice Loss
    focal_dice_loss = FocalDiceLoss(dice_weight=0.5, focal_weight=0.5)
    loss = focal_dice_loss(pred, target)
    print(f"Focal+Dice Loss: {loss.item():.4f}")
    
    print("Loss function tests passed!")
