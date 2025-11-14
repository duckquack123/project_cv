#!/usr/bin/env python3
"""
Test reconstruction using EXACT architecture from universal-style-transfer.ipynb
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import os

# EXACT architecture from notebook
vgg_encoder_conv4_1 = nn.Sequential( 
    nn.Conv2d(3,3,(1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3,64,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64,64,(3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2),(2, 2),(0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64,128,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128,128,(3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2),(2, 2),(0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128,256,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256,256,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256,256,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256,256,(3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2),(2, 2),(0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256,512,(3, 3)),
    nn.ReLU(),
)

vgg_decoder_conv4_1 = nn.Sequential( 
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512,256,(3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256,256,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256,256,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256,256,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256,128,(3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128,128,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128,64,(3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64,64,(3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64,3,(3, 3)),
)


def test_notebook_architecture():
    device = 'cpu'
    print("="*70)
    
    # Load pretrained weights
    print("\nLoading pretrained weights...")
    encoder = vgg_encoder_conv4_1
    encoder.load_state_dict(torch.load('models/vgg_normalised_conv4_1.pth', 
                                      map_location=device, weights_only=True))
    encoder.eval()
    
    decoder = vgg_decoder_conv4_1
    decoder.load_state_dict(torch.load('models/feature_invertor_conv4_1.pth', 
                                      map_location=device, weights_only=True))
    decoder.eval()
    
    # Load test image
    print("\nLoading test image...")
    img = Image.open('content/golden_gate.jpg').convert('RGB')
    transform = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    # Test reconstruction
    with torch.no_grad():
        # Encode
        feat = encoder(img_tensor)
        
        # Decode
        recon = decoder(feat)
        
        # Calculate losses
        pixel_loss = F.mse_loss(recon, img_tensor)
        recon_feat = encoder(recon)
        feature_loss = F.mse_loss(recon_feat, feat)
        
        print(f"\n  Pixel Loss:   {pixel_loss.item():.6f}")
        print(f"  Feature Loss: {feature_loss.item():.6f}")
        
        # Save reconstruction
        recon_img = recon.squeeze(0).clamp(0, 1).cpu()
        recon_pil = T.ToPILImage()(recon_img)
        os.makedirs('outputs', exist_ok=True)
        recon_pil.save('outputs/golden_gate_NOTEBOOK_ARCHITECTURE.jpg')
        print(f"\n   Saved: outputs/golden_gate_NOTEBOOK_ARCHITECTURE.jpg")
        
        # Check pixel stats
        import numpy as np
        arr = np.array(recon_pil)
    
    print("\n" + "="*70)
    print("="*70)


if __name__ == '__main__':
    test_notebook_architecture()
