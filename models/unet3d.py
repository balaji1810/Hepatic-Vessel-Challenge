import torch
import torch.nn as nn
from typing import List


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0, use_residual=False):
        super().__init__()
        
        self.use_residual = use_residual
        
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        
        if self.use_residual and in_channels != out_channels:
            self.residual_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()
    
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.use_residual:
            residual = self.residual_conv(residual)
            out = out + residual
        
        out = self.relu2(out)
        out = self.dropout2(out)
        
        return out


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0, use_residual=False):
        super().__init__()
        
        self.conv_block = ConvBlock(in_channels, out_channels, dropout, use_residual)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        conv_out = self.conv_block(x)
        pool_out = self.pool(conv_out)
        return conv_out, pool_out


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0, use_residual=False):
        super().__init__()
        
        self.upconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block = ConvBlock(out_channels * 2, out_channels, dropout, use_residual)
    
    def forward(self, x, skip):
        x = self.upconv(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv_block(x)
        return x


class UNet3D(nn.Module):
    def __init__(self, in_channels=1, out_channels=3, features=[32, 64, 128, 256, 512], 
                 dropout=0.0, use_residual=False):
        super().__init__()
        
        self.enc1 = EncoderBlock(in_channels, features[0], dropout, use_residual)
        self.enc2 = EncoderBlock(features[0], features[1], dropout, use_residual)
        self.enc3 = EncoderBlock(features[1], features[2], dropout, use_residual)
        self.enc4 = EncoderBlock(features[2], features[3], dropout, use_residual)
        
        self.bottleneck = ConvBlock(features[3], features[4], dropout, use_residual)
        
        self.dec4 = DecoderBlock(features[4], features[3], dropout, use_residual)
        self.dec3 = DecoderBlock(features[3], features[2], dropout, use_residual)
        self.dec2 = DecoderBlock(features[2], features[1], dropout, use_residual)
        self.dec1 = DecoderBlock(features[1], features[0], dropout, use_residual)
        
        self.final_conv = nn.Conv3d(features[0], out_channels, kernel_size=1)
    
    def forward(self, x):
        skip1, x = self.enc1(x)
        skip2, x = self.enc2(x)
        skip3, x = self.enc3(x)
        skip4, x = self.enc4(x)
        
        x = self.bottleneck(x)
        
        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        
        x = self.final_conv(x)
        
        return x
