import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, Tuple


VGG_LAYERS = {
    "relu1_1": 1,
    "relu2_1": 6,
    "relu3_1": 11,
    "relu4_1": 20,
    "relu5_1": 29,
}


class VGGEncoder(nn.Module):

    def __init__(self, require_grad: bool = False, use_pretrained_ust: bool = False, 
                 pretrained_path: str = None):
        super().__init__()
        
        if use_pretrained_ust or pretrained_path:
            self.vgg = self._load_pretrained_ust_vgg(pretrained_path or 'models/vgg_normalised_conv4_1.pth')
            self.layer_idxs = self._compute_pretrained_layer_idxs()
        else:
            vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
            self.vgg = vgg
            self.layer_idxs = VGG_LAYERS
            
        for p in self.vgg.parameters():
            p.requires_grad = require_grad
    
    def _load_pretrained_ust_vgg(self, path: str) -> nn.Sequential:
        
        state_dict = torch.load(path, map_location='cpu', weights_only=True)
        
        layers = []
        keys = sorted([k for k in state_dict.keys() if 'weight' in k], 
                     key=lambda x: int(x.split('.')[0]))
        
        prev_idx = -1
        for key in keys:
            idx = int(key.split('.')[0])
            if f'{idx}.weight' not in state_dict:
                continue
                
            weight = state_dict[f'{idx}.weight']
            bias = state_dict.get(f'{idx}.bias', None)
            
            if prev_idx < 5 <= idx:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            elif prev_idx < 12 <= idx:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            elif prev_idx < 25 <= idx:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            elif prev_idx < 38 <= idx:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            
            if len(weight.shape) == 4:
                out_ch, in_ch, h, w = weight.shape
                conv = nn.Conv2d(in_ch, out_ch, kernel_size=(h, w), 
                                padding=(h//2, w//2))
                conv.weight.data = weight
                if bias is not None:
                    conv.bias.data = bias
                layers.append(conv)
                layers.append(nn.ReLU(inplace=True))
            
            prev_idx = idx
        
        return nn.Sequential(*layers)

    def _compute_pretrained_layer_idxs(self) -> Dict[str, int]:
        layer_idxs = {}
        conv_count = 0
        
        for i, layer in enumerate(self.vgg):
            if isinstance(layer, nn.Conv2d):
                conv_count += 1
                if i + 1 < len(self.vgg) and isinstance(self.vgg[i + 1], nn.ReLU):
                    if conv_count == 2:
                        layer_idxs['relu1_1'] = i + 1
                    elif conv_count == 4:
                        layer_idxs['relu2_1'] = i + 1
                    elif conv_count == 6:
                        layer_idxs['relu3_1'] = i + 1
                    elif conv_count == 10:
                        layer_idxs['relu4_1'] = i + 1
                    elif conv_count == 14:
                        layer_idxs['relu5_1'] = i + 1
        
        return layer_idxs

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs: Dict[str, torch.Tensor] = {}
        h = x
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            for name, idx in self.layer_idxs.items():
                if i == idx:
                    outputs[name] = h
        return outputs

    def encode_to(self, x: torch.Tensor, target_layer: str) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        assert target_layer in self.layer_idxs, f"Unknown layer '{target_layer}'. Valid: {list(self.layer_idxs.keys())}"
        
        outputs: Dict[str, torch.Tensor] = {}
        h = x
        target_idx = self.layer_idxs[target_layer]
        
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            for name, idx in self.layer_idxs.items():
                if i == idx:
                    outputs[name] = h
            if i == target_idx:
                break
                
        return h, outputs
