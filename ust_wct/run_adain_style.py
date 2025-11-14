
import os
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

from ust_wct.encoder import VGGEncoder
from ust_wct.decoder import SimpleDecoder
from ust_wct.adain import adain_transfer


def load_image(path, size=512):
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size), Image.LANCZOS)
    
    transform = T.ToTensor()
    return transform(img).unsqueeze(0)


def save_image(tensor, path):
    img = tensor.squeeze(0).clamp(0, 1)
    img = T.ToPILImage()(img)
    
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    img.save(path)
    print(f" Saved: {path}")


def stylize_adain(content_path, style_path, output_path, decoder_path, 
                  layer='relu4_1', alpha=1.0, size=512, device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    print(f"Loading images...")
    content_img = load_image(content_path, size).to(device)
    style_img = load_image(style_path, size).to(device)
    
    print(f"\nLoading models...")
    encoder = VGGEncoder(require_grad=False).to(device).eval()
    
    decoder = SimpleDecoder(in_channels=512).to(device)
    state = torch.load(decoder_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        decoder.load_state_dict(state['state_dict'])
    else:
        decoder.load_state_dict(state)
    decoder.eval()
    print(f"  Decoder: {decoder_path}")
    
    with torch.no_grad():
        content_feats = encoder(content_img)
        style_feats = encoder(style_img)
        
        content_feat = content_feats[layer]
        style_feat = style_feats[layer]
        
        stylized_feat = adain_transfer(content_feat, style_feat, alpha=alpha)
        
        output = decoder(stylized_feat)
        
        if output.shape[2:] != content_img.shape[2:]:
            output = F.interpolate(output, size=content_img.shape[2:], 
                                 mode='bilinear', align_corners=False)
    
    save_image(output, output_path)


if __name__ == '__main__':
    DECODER = 'checkpoints/decoder_r41_complex.pth'
    OUTPUT_DIR = 'outputs/adain'
    
    content_images = [
        'content/golden_gate.jpg',
        'content/plain_shirt_woman.jpg',
    ]
    
    style_images = [
        'style/starry_night.jpg',
        'style/great_wave.jpg',
        'style/Claude_Monet_Water_Lilies.jpg',
    ]
    
    print("=" * 70)
    print("AdaIN Style Transfer with decoder_r41_complex")
    print("=" * 70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    for content in content_images:
        if not os.path.exists(content):
            continue
            
        content_name = os.path.splitext(os.path.basename(content))[0]
        
        for style in style_images:
            if not os.path.exists(style):
                continue
                
            style_name = os.path.splitext(os.path.basename(style))[0]
            output_path = f"{OUTPUT_DIR}/{content_name}_{style_name}_adain.jpg"
            
            print(f"\n{'='*70}")
            print(f"{'='*70}")
            
            stylize_adain(
                content_path=content,
                style_path=style,
                output_path=output_path,
                decoder_path=DECODER,
                layer='relu4_1',
                alpha=1.0,
                size=512,
                device='cuda'
            )
    
    print("\n" + "=" * 70)
    print(f" All outputs saved to: {OUTPUT_DIR}/")
    print("=" * 70)
