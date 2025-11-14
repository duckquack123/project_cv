import torch
import torch.nn as nn
from typing import Optional


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3, 1, 0),
            nn.InstanceNorm2d(channels), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3, 1, 0),
            nn.InstanceNorm2d(channels)
        )
    
    def forward(self, x):
        return x + self.block(x)


class SimpleDecoder(nn.Module):
    

    def __init__(self, in_channels: int = 512, num_upsamples: int = 3, use_residual: bool = True):
        super().__init__()
        c = in_channels
        self.use_residual = use_residual
        layers = []
        
        layers += [
            nn.ReflectionPad2d(1), nn.Conv2d(c, 256, 3, 1, 0),
            nn.InstanceNorm2d(256), nn.ReLU(inplace=True),
        ]
        
        if use_residual:
            layers += [ResidualBlock(256), ResidualBlock(256)]
        else:
            layers += [
                nn.ReflectionPad2d(1), nn.Conv2d(256, 256, 3, 1, 0),
                nn.InstanceNorm2d(256), nn.ReLU(inplace=True),
            ]
        
        prev_c = 256

        for i in range(num_upsamples):
            layers += [nn.Upsample(scale_factor=2, mode="nearest")]
            
            if i < max(0, num_upsamples - 2):
                out_c = 256
            elif i == max(0, num_upsamples - 2):
                out_c = 128
            else:
                out_c = 64
            
            layers += [
                nn.ReflectionPad2d(1), nn.Conv2d(prev_c, out_c, 3, 1, 0),
                nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True),
                nn.ReflectionPad2d(1), nn.Conv2d(out_c, out_c, 3, 1, 0),
                nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True),
            ]
            prev_c = out_c

        
        layers += [
            nn.ReflectionPad2d(1), nn.Conv2d(prev_c, 64, 3, 1, 0),
            nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1), nn.Conv2d(64, 3, 3, 1, 0),
            nn.Tanh() 
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return (out + 1) / 2


def load_decoder(path: Optional[str], in_channels: int = 512, map_location: Optional[str] = None, num_upsamples: Optional[int] = None, use_residual: bool = True) -> SimpleDecoder:
    
    if num_upsamples is None:
        if in_channels >= 512:
            num_upsamples = 3  
        elif in_channels >= 256:
            num_upsamples = 2
        elif in_channels >= 128:
            num_upsamples = 1
        else:
            num_upsamples = 0
    dec = SimpleDecoder(in_channels=in_channels, num_upsamples=num_upsamples, use_residual=use_residual)
    if path:
        state = torch.load(path, map_location=map_location)
        
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        dec.load_state_dict(state, strict=False)
    return dec
