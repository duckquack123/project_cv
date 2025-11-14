
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import os


class PretrainedEncoder(torch.nn.Module):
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
        
        self.net = torch.nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)


class PretrainedDecoder(torch.nn.Module):
    def __init__(self, state_dict, level='conv4_1'):
        super().__init__()
        
        layers = []
        
        conv = torch.nn.Conv2d(512, 256, 3, 1, 1)
        conv.weight.data = state_dict['1.weight']
        conv.bias.data = state_dict['1.bias']
        layers.extend([conv, torch.nn.ReLU(True)])
        
        layers.append(torch.nn.Upsample(scale_factor=2, mode='nearest'))
        
        conv = torch.nn.Conv2d(256, 256, 3, 1, 1)
        conv.weight.data = state_dict['5.weight']
        conv.bias.data = state_dict['5.bias']
        layers.extend([conv, torch.nn.ReLU(True)])
        
        conv = torch.nn.Conv2d(256, 256, 3, 1, 1)
        conv.weight.data = state_dict['8.weight']
        conv.bias.data = state_dict['8.bias']
        layers.extend([conv, torch.nn.ReLU(True)])
        
        conv = torch.nn.Conv2d(256, 256, 3, 1, 1)
        conv.weight.data = state_dict['11.weight']
        conv.bias.data = state_dict['11.bias']
        layers.extend([conv, torch.nn.ReLU(True)])
        
        conv = torch.nn.Conv2d(256, 128, 3, 1, 1)
        conv.weight.data = state_dict['14.weight']
        conv.bias.data = state_dict['14.bias']
        layers.extend([conv, torch.nn.ReLU(True)])
        
        layers.append(torch.nn.Upsample(scale_factor=2, mode='nearest'))
        
        conv = torch.nn.Conv2d(128, 128, 3, 1, 1)
        conv.weight.data = state_dict['18.weight']
        conv.bias.data = state_dict['18.bias']
        layers.extend([conv, torch.nn.ReLU(True)])
        
        conv = torch.nn.Conv2d(128, 64, 3, 1, 1)
        conv.weight.data = state_dict['21.weight']
        conv.bias.data = state_dict['21.bias']
        layers.extend([conv, torch.nn.ReLU(True)])
        
        layers.append(torch.nn.Upsample(scale_factor=2, mode='nearest'))
        
        conv = torch.nn.Conv2d(64, 64, 3, 1, 1)
        conv.weight.data = state_dict['25.weight']
        conv.bias.data = state_dict['25.bias']
        layers.extend([conv, torch.nn.ReLU(True)])
        
        conv = torch.nn.Conv2d(64, 3, 3, 1, 1)
        conv.weight.data = state_dict['28.weight']
        conv.bias.data = state_dict['28.bias']
        layers.append(conv)
        
        self.net = torch.nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)


def load_image(path, size=256):
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size), Image.LANCZOS)
    transform = T.ToTensor()
    return transform(img).unsqueeze(0)


def save_image(tensor, path):
    img = tensor.squeeze(0).clamp(0, 1).cpu()
    img_pil = T.ToPILImage()(img)
    img_pil.save(path)
    print(f"  Saved: {path}")


def test_pretrained_style_decoder():
    
    device = torch.device('cpu')
    print("="*70)
    
    encoder_path = 'models/vgg_normalised_conv4_1.pth'
    print(f"Loading encoder: {encoder_path}")
    enc_state = torch.load(encoder_path, map_location=device, weights_only=True)
    encoder = PretrainedEncoder(enc_state).to(device)
    encoder.eval()
    
    decoder_path_orig = 'models/feature_invertor_conv4_1.pth'
    print(f"Loading PRETRAINED decoder: {decoder_path_orig}")
    dec_state_orig = torch.load(decoder_path_orig, map_location=device, weights_only=True)
    decoder_orig = PretrainedDecoder(dec_state_orig).to(device)
    decoder_orig.eval()
    
    decoder_path_ours = 'checkpoints/decoder_relu4_1_pretrained_style_70000.pth'
    print(f"Loading OUR TRAINED decoder: {decoder_path_ours}")
    dec_state_ours_raw = torch.load(decoder_path_ours, map_location=device, weights_only=False)
    
    dec_state_ours = {}
    for key, value in dec_state_ours_raw.items():
        if key.startswith('decoder.'):
            new_key = key.replace('decoder.', '')
            dec_state_ours[new_key] = value
    
    decoder_ours = PretrainedDecoder(dec_state_ours).to(device)
    decoder_ours.eval()
    
    test_images = ['content/golden_gate.jpg', 'content/plain_shirt_woman.jpg']
    
    print("="*70)
    print("Reconstruction Results:")
    print("="*70)
    
    for img_path in test_images:
        if not os.path.exists(img_path):
            continue
        
        img = load_image(img_path).to(device)
        
        with torch.no_grad():
            feat = encoder(img)
            
            recon_orig = decoder_orig(feat)
            if recon_orig.shape[2:] != img.shape[2:]:
                recon_orig = F.interpolate(recon_orig, size=img.shape[2:], 
                                          mode='bilinear', align_corners=False)
            
            pp_loss_orig = F.mse_loss(recon_orig, img).item()
            recon_feat_orig = encoder(recon_orig)
            feat_loss_orig = F.mse_loss(recon_feat_orig, feat).item()
            
            recon_ours = decoder_ours(feat)
            if recon_ours.shape[2:] != img.shape[2:]:
                recon_ours = F.interpolate(recon_ours, size=img.shape[2:], 
                                          mode='bilinear', align_corners=False)
            
            pp_loss_ours = F.mse_loss(recon_ours, img).item()
            recon_feat_ours = encoder(recon_ours)
            feat_loss_ours = F.mse_loss(recon_feat_ours, feat).item()
        
        basename = os.path.splitext(os.path.basename(img_path))[0]
        save_image(img, f'outputs/{basename}_original.jpg')
        save_image(recon_orig, f'outputs/{basename}_recon_PRETRAINED.jpg')
        save_image(recon_ours, f'outputs/{basename}_recon_OURS.jpg')
        
        print(f"\n  PRETRAINED decoder:")
        print(f"    Pixel Loss:   {pp_loss_orig:.6f}")
        print(f"    Feature Loss: {feat_loss_orig:.6f}")
        
        print(f"\n  OUR TRAINED decoder:")
        print(f"    Pixel Loss:   {pp_loss_ours:.6f}")
        print(f"    Feature Loss: {feat_loss_ours:.6f}")
        
        improvement = ((feat_loss_orig - feat_loss_ours) / feat_loss_orig * 100)
        print(f"\n  → Improvement: {improvement:+.2f}%")
    
    print("\n" + "="*70)
    print("="*70)


if __name__ == '__main__':
    test_pretrained_style_decoder()
