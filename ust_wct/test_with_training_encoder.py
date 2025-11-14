#!/usr/bin/env python3

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import sys
import os

sys.path.insert(0, '/csehome/m25csa007/m25csa007')
from ust_wct.encoder import VGGEncoder
from ust_wct.decoder_pretrained_style import PretrainedStyleDecoder

def test_with_training_encoder():
    device = 'cpu'
    print("="*70)
    print("="*70)
    
    print("\n[1/3] Loading models...")
    encoder = VGGEncoder(require_grad=False, use_pretrained_ust=True, 
                        pretrained_path='models/vgg_normalised_conv4_1.pth')
    encoder.eval()
    
    decoder = PretrainedStyleDecoder(level='relu4_1')
    checkpoint = torch.load('checkpoints/decoder_relu4_1_pretrained_style_70000.pth',
                           map_location=device, weights_only=True)
    decoder.load_state_dict(checkpoint)
    decoder.eval()
    
    print("\n[2/3] Loading test image...")
    img = Image.open('content/golden_gate.jpg').convert('RGB')
    transform = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        feats = encoder(img_tensor)
        feat = feats['relu4_1']
        
        recon = decoder(feat)
        
        pixel_loss = F.mse_loss(recon, img_tensor)
        recon_feat = encoder(recon)['relu4_1']
        feature_loss = F.mse_loss(recon_feat, feat)
        
        print(f"\n  Pixel Loss:   {pixel_loss.item():.6f}")
        print(f"  Feature Loss: {feature_loss.item():.6f}")
        
        recon_img = recon.squeeze(0).clamp(0, 1).cpu()
        recon_pil = T.ToPILImage()(recon_img)
        os.makedirs('outputs', exist_ok=True)
        recon_pil.save('outputs/golden_gate_TRAINING_ENCODER_70k.jpg')
        print(f"\n   Saved: outputs/golden_gate_TRAINING_ENCODER_70k.jpg")
        
        import numpy as np
        arr = np.array(recon_pil)
    
    print("\n" + "="*70)
    print("="*70)
    print(f"  Training feature loss (iter 139k): 0.154847")
    print(f"  Our test feature loss:             {feature_loss.item():.6f}")
    
   
    
    print("\n" + "="*70)
    print("="*70)

if __name__ == '__main__':
    test_with_training_encoder()
