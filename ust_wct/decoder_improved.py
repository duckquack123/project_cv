import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ConvBlock(nn.Module):
    
    def __init__(self, in_channels, out_channels, use_residual=False):
        super().__init__()
        self.use_residual = use_residual and (in_channels == out_channels)
        
        self.conv = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, out_channels, 3, 1, 0),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.ReLU(inplace=True)
        )
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        out = self.conv(x)
        if self.use_residual:
            out = out + x
        return out


class UpsampleBlock(nn.Module):
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 
                                     kernel_size=4, stride=2, padding=1)
        self.norm = nn.InstanceNorm2d(out_channels, affine=True)
        self.relu = nn.ReLU(inplace=True)
        
        nn.init.kaiming_normal_(self.up.weight, mode='fan_out', nonlinearity='relu')
        if self.up.bias is not None:
            nn.init.constant_(self.up.bias, 0)
    
    def forward(self, x):
        return self.relu(self.norm(self.up(x)))


class ImprovedDecoder(nn.Module):

    def __init__(self, level: str = 'relu4_1'):
        super().__init__()
        self.level = level
        
        if level == 'relu1_1':
            self.decoder = nn.Sequential(
                nn.ReflectionPad2d(1),
                nn.Conv2d(64, 3, 3, 1, 0),
            )
        
        elif level == 'relu2_1':
            self.decoder = nn.Sequential(
                ConvBlock(128, 128, use_residual=True),
                ConvBlock(128, 64),
                UpsampleBlock(64, 64),
                ConvBlock(64, 64, use_residual=True),
                nn.ReflectionPad2d(1),
                nn.Conv2d(64, 3, 3, 1, 0),
            )
        
        elif level == 'relu3_1':
            self.decoder = nn.Sequential(
                ConvBlock(256, 256, use_residual=True),
                ConvBlock(256, 128),
                UpsampleBlock(128, 128),
                ConvBlock(128, 128, use_residual=True),
                ConvBlock(128, 64),
                UpsampleBlock(64, 64),
                ConvBlock(64, 64, use_residual=True),
                nn.ReflectionPad2d(1),
                nn.Conv2d(64, 3, 3, 1, 0),
            )
        
        elif level == 'relu4_1':
            self.decoder = nn.Sequential(
                ConvBlock(512, 512, use_residual=True),
                ConvBlock(512, 512, use_residual=True),
                
                ConvBlock(512, 256),
                UpsampleBlock(256, 256),
                
                ConvBlock(256, 256, use_residual=True),
                ConvBlock(256, 256, use_residual=True),
                
                ConvBlock(256, 128),
                UpsampleBlock(128, 128),
                
                ConvBlock(128, 128, use_residual=True),
                
                ConvBlock(128, 64),
                UpsampleBlock(64, 64),
                
                ConvBlock(64, 64, use_residual=True),
                
                nn.ReflectionPad2d(1),
                nn.Conv2d(64, 3, 3, 1, 0),
            )
        
        elif level == 'relu5_1':
            self.decoder = nn.Sequential(
                ConvBlock(512, 512, use_residual=True),
                ConvBlock(512, 512, use_residual=True),
                ConvBlock(512, 512, use_residual=True),
                
                ConvBlock(512, 256),
                UpsampleBlock(256, 256),
                
                ConvBlock(256, 256, use_residual=True),
                ConvBlock(256, 256, use_residual=True),
                
                ConvBlock(256, 128),
                UpsampleBlock(128, 128),
                
                ConvBlock(128, 128, use_residual=True),
                
                ConvBlock(128, 64),
                UpsampleBlock(64, 64),
                
                ConvBlock(64, 64, use_residual=True),
                
                UpsampleBlock(64, 64),
                ConvBlock(64, 64, use_residual=True),
                
                nn.ReflectionPad2d(1),
                nn.Conv2d(64, 3, 3, 1, 0),
            )
        
        else:
            raise ValueError(f"Invalid level: {level}. Must be one of relu1_1, relu2_1, relu3_1, relu4_1, relu5_1")
        
        self._init_output_layer()
    
    def _init_output_layer(self):
        for module in reversed(list(self.decoder.modules())):
            if isinstance(module, nn.Conv2d) and module.out_channels == 3:
                nn.init.normal_(module.weight, mean=0, std=0.001)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
                break

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


def load_improved_decoder(path: Optional[str], level: str = 'relu4_1', map_location: Optional[str] = None) -> ImprovedDecoder:
    decoder = ImprovedDecoder(level=level)
    
    if path:
        state_dict = torch.load(path, map_location=map_location, weights_only=True)
        decoder.load_state_dict(state_dict)
        decoder.eval()
    
    return decoder
