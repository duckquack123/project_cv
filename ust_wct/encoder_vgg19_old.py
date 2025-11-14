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

    def __init__(self, require_grad: bool = False):
        super().__init__()
        
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        
        for p in vgg.parameters():
            p.requires_grad = require_grad
            
        self.vgg = vgg
        self.layer_idxs = VGG_LAYERS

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
