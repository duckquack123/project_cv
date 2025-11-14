
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import os

from ust_wct.encoder import VGGEncoder


class PretrainedDecoder(torch.nn.Module):
    def __init__(self, state_dict):
        super().__init__()
        layers = []
        keys = sorted([k for k in state_dict.keys() if 'weight' in k], 
                     key=lambda x: int(x.split('.')[0]))
        
        for key in keys:
            idx = int(key.split('.')[0])
            if f'{idx}.weight' in state_dict:
                weight = state_dict[f'{idx}.weight']
                bias = state_dict.get(f'{idx}.bias', None)
                
                if len(weight.shape) == 4:
                    out_ch, in_ch, h, w = weight.shape
                    conv = torch.nn.Conv2d(in_ch, out_ch, kernel_size=(h, w), 
                                          padding=(h//2, w//2))
                    conv.weight.data = weight
                    if bias is not None:
                        conv.bias.data = bias
                    layers.append(conv)
                    layers.append(torch.nn.ReLU(inplace=True))
        
        self.net = torch.nn.Sequential(*layers[:-1])
    
    def forward(self, x):
        return self.net(x)


def load_image(path, size=256):
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size), Image.LANCZOS)
    transform = T.ToTensor()
    return transform(img).unsqueeze(0)


def test_reconstruction_loss(image_path, encoder, decoder, layer, device='cuda'):
    img = load_image(image_path).to(device)
    
    with torch.no_grad():
        feats = encoder(img)
        feat = feats[layer]
        
        recon = decoder(feat)
        
        if recon.shape[2:] != img.shape[2:]:
            recon = F.interpolate(recon, size=img.shape[2:], mode='bilinear', align_corners=False)
        
        per_pixel_loss = F.mse_loss(recon, img).item()
        
        recon_feats = encoder(recon)
        recon_feat = recon_feats[layer]
        feature_loss = F.mse_loss(recon_feat, feat).item()
    
    return per_pixel_loss, feature_loss


def evaluate_pretrained_decoders():
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    encoder = VGGEncoder(require_grad=False, use_pretrained_ust=True,
                         pretrained_path='models/vgg_normalised_conv4_1.pth').to(device).eval()
    
    test_images = []
    for img_path in ['content/golden_gate.jpg', 'content/plain_shirt_woman.jpg', 
                     'style/starry_night.jpg']:
        if os.path.exists(img_path):
            test_images.append(img_path)
    
    if not test_images:
        print(" No test images found!")
        return
    
    print(f"Test images: {len(test_images)}")
    for img in test_images:
        print(f"  - {img}")
    
    decoders = {
        'feature_invertor_conv1_1.pth': 'relu1_1',
        'feature_invertor_conv2_1.pth': 'relu2_1',
        'feature_invertor_conv3_1.pth': 'relu3_1',
        'feature_invertor_conv4_1.pth': 'relu4_1',
        'feature_invertor_conv5_1.pth': 'relu5_1',
    }
    
    print("=" * 90)
    print(f"{'Decoder':<35} {'Layer':<12} {'Pixel Loss':<15} {'Feature Loss':<15} {'Status':<10}")
    print("=" * 90)
    
    for decoder_name, layer in decoders.items():
        decoder_path = f'models/{decoder_name}'
        
        if not os.path.exists(decoder_path):
            print(f"{decoder_name:<35} {layer:<12} {'N/A':<15} {'N/A':<15} {'Missing':<10}")
            continue
        
        try:
            state_dict = torch.load(decoder_path, map_location=device, weights_only=True)
            decoder = PretrainedDecoder(state_dict).to(device)
            decoder.eval()
            
            pp_losses = []
            feat_losses = []
            
            for img_path in test_images:
                pp_loss, feat_loss = test_reconstruction_loss(
                    img_path, encoder, decoder, layer, device
                )
                pp_losses.append(pp_loss)
                feat_losses.append(feat_loss)
            
            avg_pp = sum(pp_losses) / len(pp_losses)
            avg_feat = sum(feat_losses) / len(feat_losses)
            
            if avg_pp < 0.01 and avg_feat < 0.1:
                status = " Excellent"
            elif avg_pp < 0.05 and avg_feat < 0.5:
                status = " Good"
            elif avg_pp < 0.1 and avg_feat < 1.0:
                status = " Fair"
            else:
                status = " Poor"
            
            print(f"{decoder_name:<35} {layer:<12} {avg_pp:<15.6f} {avg_feat:<15.6f} {status:<10}")
            
        except Exception as e:
            print(f"{decoder_name:<35} {layer:<12} {'Error':<15} {'Error':<15} {str(e)[:10]:<10}")
    
    print("=" * 90)
    
    print("Loss Guidelines:")
    print("      These are the pretrained decoders from Universal Style Transfer paper")


if __name__ == '__main__':
    print("=" * 90)
    print("Pretrained Decoder Evaluation (models/ directory)")
    print("=" * 90)
    
    evaluate_pretrained_decoders()
    
    print("\n Evaluation complete!")
