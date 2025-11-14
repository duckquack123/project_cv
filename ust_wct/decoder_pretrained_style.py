

import torch
import torch.nn as nn
from typing import Optional


class PretrainedStyleDecoder(nn.Module):
    
    def __init__(self, level: str = 'relu4_1'):
        super().__init__()
        self.level = level
        
        if level == 'relu4_1':
            self.decoder = self._build_relu4_1_decoder()
        elif level == 'relu3_1':
            self.decoder = self._build_relu3_1_decoder()
        elif level == 'relu2_1':
            self.decoder = self._build_relu2_1_decoder()
        elif level == 'relu1_1':
            self.decoder = self._build_relu1_1_decoder()
        elif level == 'relu5_1':
            self.decoder = self._build_relu5_1_decoder()
        else:
            raise ValueError(f"Unsupported level: {level}")
    
    def _build_relu4_1_decoder(self) -> nn.Sequential:
        return nn.Sequential(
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
    
    def _build_relu3_1_decoder(self) -> nn.Sequential:
        return nn.Sequential(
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
    
    def _build_relu2_1_decoder(self) -> nn.Sequential:
        return nn.Sequential(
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
    
    def _build_relu1_1_decoder(self) -> nn.Sequential:
        return nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 64, 3, 1, 0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 3, 3, 1, 0),
        )
    
    def _build_relu5_1_decoder(self) -> nn.Sequential:
        return nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, 3, 1, 0),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 512, 3, 1, 0),
            nn.ReLU(inplace=True),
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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)
    
    def load_pretrained(self, checkpoint_path: str, device: str = 'cpu'):
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        
        new_state_dict = {}
        conv_idx_mapping = {
            '1': 1,
            '5': 5,
            '8': 8,
            '11': 11,
            '14': 14,
            '18': 18,
            '21': 21,
            '25': 25,
            '28': 28,
        }
        
        for old_key, new_idx in conv_idx_mapping.items():
            for param_type in ['weight', 'bias']:
                old_param_key = f'{old_key}.{param_type}'
                new_param_key = f'decoder.{new_idx}.{param_type}'
                
                if old_param_key in state_dict:
                    new_state_dict[new_param_key] = state_dict[old_param_key]
        
        self.load_state_dict(new_state_dict, strict=False)
        print(f" Loaded pretrained decoder from {checkpoint_path}")
        print(f"  Loaded {len(new_state_dict)} parameters")


def load_pretrained_decoder(level: str = 'relu4_1', device: str = 'cpu') -> PretrainedStyleDecoder:
    level_to_file = {
        'relu1_1': 'models/feature_invertor_conv1_1.pth',
        'relu2_1': 'models/feature_invertor_conv2_1.pth',
        'relu3_1': 'models/feature_invertor_conv3_1.pth',
        'relu4_1': 'models/feature_invertor_conv4_1.pth',
        'relu5_1': 'models/feature_invertor_conv5_1.pth',
    }
    
    decoder = PretrainedStyleDecoder(level=level).to(device)
    checkpoint_path = level_to_file[level]
    decoder.load_pretrained(checkpoint_path, device=device)
    
    return decoder


if __name__ == '__main__':
    print("="*70)
    
    decoder = PretrainedStyleDecoder(level='relu4_1')
    print(f"\nDecoder architecture for relu4_1:")
    print(f"Total parameters: {sum(p.numel() for p in decoder.parameters()):,}")
    
    x = torch.randn(2, 512, 32, 32)
    y = decoder(x)
    print(f"\nForward pass test:")
    
    print("\n" + "="*70)
    decoder = load_pretrained_decoder(level='relu4_1', device='cpu')
    print(" Successfully loaded pretrained decoder!")
