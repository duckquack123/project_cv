import torch
import torch.nn as nn
from typing import Optional


class NotebookDecoder(nn.Module):

    def __init__(self, level: str = 'relu4_1'):
        super().__init__()
        self.level = level
        
        if level == 'relu1_1':
            self.decoder = nn.Sequential(
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(64, 3, (3, 3)),
            )
        
        elif level == 'relu2_1':
            self.decoder = nn.Sequential(
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(128, 64, (3, 3)),
                nn.ReLU(),
                nn.Upsample(scale_factor=2),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(64, 64, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(64, 3, (3, 3)),
            )
        
        elif level == 'relu3_1':
            self.decoder = nn.Sequential(
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(256, 128, (3, 3)),
                nn.ReLU(),
                nn.Upsample(scale_factor=2),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(128, 128, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(128, 64, (3, 3)),
                nn.ReLU(),
                nn.Upsample(scale_factor=2),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(64, 64, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(64, 3, (3, 3)),
            )
        
        elif level == 'relu4_1':
            self.decoder = nn.Sequential(
                nn.ReflectionPad2d(1),
                nn.Conv2d(512, 256, 3, 1, 0),
                nn.ReLU(inplace=True),

                nn.Upsample(scale_factor=2, mode='nearest'),

                nn.ReflectionPad2d(1),
                nn.Conv2d(256, 256, 3, 1, 0),
                nn.ReLU(inplace=True),
                nn.ReflectionPad2d(1),
                nn.Conv2d(256, 256, 3, 1, 0),
                nn.ReLU(inplace=True),
                nn.ReflectionPad2d(1),
                nn.Conv2d(256, 256, 3, 1, 0),
                nn.ReLU(inplace=True),

                nn.ReflectionPad2d(1),
                nn.Conv2d(256, 128, 3, 1, 0),
                nn.ReLU(inplace=True),

                nn.Upsample(scale_factor=2, mode='nearest'),

                nn.ReflectionPad2d(1),
                nn.Conv2d(128, 128, 3, 1, 0),
                nn.ReLU(inplace=True),
                nn.ReflectionPad2d(1),
                nn.Conv2d(128, 64, 3, 1, 0),
                nn.ReLU(inplace=True),

                nn.Upsample(scale_factor=2, mode='nearest'),

                nn.ReflectionPad2d(1),
                nn.Conv2d(64, 64, 3, 1, 0),
                nn.ReLU(inplace=True),
                nn.ReflectionPad2d(1),
                nn.Conv2d(64, 3, 3, 1, 0),
            )
 
        elif level == 'relu5_1':
            self.decoder = nn.Sequential(
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(512, 512, (3, 3)),
                nn.ReLU(),
                nn.Upsample(scale_factor=2),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(512, 512, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(512, 512, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(512, 512, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(512, 256, (3, 3)),
                nn.ReLU(),
                nn.Upsample(scale_factor=2),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(256, 256, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(256, 256, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(256, 256, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(256, 128, (3, 3)),
                nn.ReLU(),
                nn.Upsample(scale_factor=2),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(128, 128, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(128, 64, (3, 3)),
                nn.ReLU(),
                nn.Upsample(scale_factor=2),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(64, 64, (3, 3)),
                nn.ReLU(),
                nn.ReflectionPad2d((1, 1, 1, 1)),
                nn.Conv2d(64, 3, (3, 3)),
            )
        
        else:
            raise ValueError(f"Invalid level: {level}. Must be one of relu1_1, relu2_1, relu3_1, relu4_1, relu5_1")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


def load_notebook_decoder(path: Optional[str], level: str = 'relu4_1', map_location: Optional[str] = None) -> NotebookDecoder:
    
    dec = NotebookDecoder(level=level)
    
    if path:
        state = torch.load(path, map_location=map_location, weights_only=True)
        
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        
        dec.load_state_dict(state, strict=False)
    
    return dec
