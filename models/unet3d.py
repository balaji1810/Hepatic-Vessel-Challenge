"""
3D U-Net architecture for medical image segmentation.
Implements encoder-decoder structure with skip connections.
"""

import torch
import torch.nn as nn
from typing import List


class ConvBlock(nn.Module):
    """
    Basic convolutional block with two convolutions.
    Each convolution is followed by batch normalization and ReLU activation.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        use_residual: bool = False,
        normalization: str = "batch"
    ):
        super().__init__()
        
        self.use_residual = use_residual
        
        # First convolution
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = self._get_normalization(normalization, out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        
        # Second convolution
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = self._get_normalization(normalization, out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        
        # Residual connection (1x1 conv to match channels)
        if self.use_residual and in_channels != out_channels:
            self.residual_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()
    
    def _get_normalization(self, norm_type: str, num_channels: int):
        """Get normalization layer based on type."""
        if norm_type == "batch":
            return nn.BatchNorm3d(num_channels)
        elif norm_type == "instance":
            return nn.InstanceNorm3d(num_channels)
        elif norm_type == "group":
            return nn.GroupNorm(num_groups=8, num_channels=num_channels)
        else:
            return nn.Identity()
    
    def forward(self, x):
        residual = x
        
        # First conv block
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        
        # Second conv block
        out = self.conv2(out)
        out = self.norm2(out)
        
        # Add residual connection
        if self.use_residual:
            residual = self.residual_conv(residual)
            out = out + residual
        
        out = self.relu2(out)
        out = self.dropout2(out)
        
        return out


class EncoderBlock(nn.Module):
    """
    Encoder block: ConvBlock followed by MaxPooling.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        use_residual: bool = False,
        normalization: str = "batch"
    ):
        super().__init__()
        
        self.conv_block = ConvBlock(
            in_channels, out_channels, dropout, use_residual, normalization
        )
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        # Apply convolutions (save for skip connection)
        conv_out = self.conv_block(x)
        # Apply pooling (pass to next encoder)
        pool_out = self.pool(conv_out)
        
        return conv_out, pool_out


class DecoderBlock(nn.Module):
    """
    Decoder block: Upsampling followed by concatenation with skip connection and ConvBlock.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        use_residual: bool = False,
        normalization: str = "batch"
    ):
        super().__init__()
        
        # Transposed convolution for upsampling
        self.upconv = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        
        # Convolution block after concatenation
        # Input channels = out_channels (from upconv) + out_channels (from skip)
        self.conv_block = ConvBlock(
            out_channels * 2, out_channels, dropout, use_residual, normalization
        )
    
    def forward(self, x, skip):
        # Upsample
        x = self.upconv(x)
        
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Apply convolutions
        x = self.conv_block(x)
        
        return x


class UNet3D(nn.Module):
    """
    3D U-Net for volumetric medical image segmentation.
    
    Architecture:
        - Encoder: 4 encoder blocks with increasing feature maps
        - Bottleneck: ConvBlock at the bottom
        - Decoder: 4 decoder blocks with decreasing feature maps
        - Output: 1x1x1 convolution to produce segmentation maps
    
    Features:
        - Residual connections in conv blocks
        - Batch/Instance/Group normalization
        - Dropout for regularization
        - Deep supervision (optional)
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 3,
        features: List[int] = [32, 64, 128, 256, 512],
        dropout: float = 0.2,
        use_residual: bool = True,
        normalization: str = "batch",
        use_deep_supervision: bool = False
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_deep_supervision = use_deep_supervision
        
        # Encoder
        self.encoders = nn.ModuleList()
        in_ch = in_channels
        for feat in features[:-1]:
            self.encoders.append(
                EncoderBlock(in_ch, feat, dropout, use_residual, normalization)
            )
            in_ch = feat
        
        # Bottleneck
        self.bottleneck = ConvBlock(
            features[-2], features[-1], dropout, use_residual, normalization
        )
        
        # Decoder
        self.decoders = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            self.decoders.append(
                DecoderBlock(
                    features[i], features[i-1], dropout, use_residual, normalization
                )
            )
        
        # Final output layer
        self.final_conv = nn.Conv3d(features[0], out_channels, kernel_size=1)
        
        # Deep supervision outputs (auxiliary outputs from intermediate layers)
        if use_deep_supervision:
            self.deep_outputs = nn.ModuleList()
            for i in range(len(features) - 1):
                self.deep_outputs.append(
                    nn.Conv3d(features[i], out_channels, kernel_size=1)
                )
    
    def forward(self, x):
        # Encoder path (store skip connections)
        skip_connections = []
        
        for encoder in self.encoders:
            skip, x = encoder(x)
            skip_connections.append(skip)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder path (use skip connections in reverse order)
        skip_connections = skip_connections[::-1]
        
        deep_outputs = []
        for i, decoder in enumerate(self.decoders):
            x = decoder(x, skip_connections[i])
            
            # Store intermediate outputs for deep supervision
            if self.use_deep_supervision and i < len(self.deep_outputs):
                deep_out = self.deep_outputs[i](x)
                deep_outputs.append(deep_out)
        
        # Final output
        output = self.final_conv(x)
        
        if self.use_deep_supervision and self.training:
            # Return main output + auxiliary outputs during training
            return output, deep_outputs
        else:
            return output
    
    def get_num_parameters(self):
        """Calculate total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_unet3d(config):
    """
    Factory function to create 3D U-Net from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        UNet3D model
    """
    model_config = config['model']
    
    model = UNet3D(
        in_channels=model_config['in_channels'],
        out_channels=model_config['out_channels'],
        features=model_config['features'],
        dropout=model_config['dropout'],
        use_residual=model_config['use_residual'],
        normalization=model_config['normalization'],
        use_deep_supervision=model_config['use_deep_supervision'],
    )
    
    num_params = model.get_num_parameters()
    print(f"Created UNet3D with {num_params:,} parameters")
    
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing UNet3D model...")
    
    model = UNet3D(
        in_channels=1,
        out_channels=3,
        features=[32, 64, 128, 256, 512],
        dropout=0.2,
        use_residual=True,
        use_deep_supervision=True
    )
    
    # Test input
    x = torch.randn(1, 1, 96, 96, 96)  # Batch=1, Channel=1, D=96, H=96, W=96
    
    print(f"Input shape: {x.shape}")
    print(f"Model parameters: {model.get_num_parameters():,}")
    
    # Forward pass
    model.train()
    output, deep_outputs = model(x)
    print(f"Output shape: {output.shape}")
    print(f"Deep supervision outputs: {len(deep_outputs)}")
    
    model.eval()
    with torch.no_grad():
        output = model(x)
        print(f"Inference output shape: {output.shape}")
    
    print("Model test passed!")
