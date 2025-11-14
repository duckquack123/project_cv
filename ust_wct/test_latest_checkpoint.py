import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import os
from pathlib import Path

from ust_wct.encoder import VGGEncoder
from ust_wct.decoder_notebook import NotebookDecoder
from ust_wct.adain import adain_transfer
from ust_wct.wct import wct


def load_image(path, size=512):
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size), Image.LANCZOS)
    transform = T.ToTensor()
    return transform(img).unsqueeze(0)


def save_image(tensor, path):
    img = tensor.squeeze(0).clamp(0, 1)
    img = T.ToPILImage()(img)
    img.save(path)
    print(f"  Saved: {path}")


def test_checkpoint(checkpoint_path, device='cuda'):
    
    enc = VGGEncoder(require_grad=False, use_pretrained_ust=True,
                     pretrained_path='models/vgg_normalised_conv4_1.pth').to(device).eval()
    dec = NotebookDecoder(level='relu4_1').to(device)
    
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    dec.load_state_dict(state, strict=False)
    dec.eval()
    
    
    content_images = ['content/golden_gate.jpg', 'content/plain_shirt_woman.jpg']
    style_images = ['style/starry_night.jpg', 'style/candy.jpg']
    
    output_dir = Path('outputs/checkpoint_test')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt_name = Path(checkpoint_path).stem.replace('decoder_relu4_1_improved_', 'iter')
    
    count = 0
    
    with torch.no_grad():
        for content_path in content_images:
            if not os.path.exists(content_path):
                continue
                
            for style_path in style_images:
                if not os.path.exists(style_path):
                    continue
                
                content = load_image(content_path).to(device)
                style = load_image(style_path).to(device)
                
                c_name = Path(content_path).stem
                s_name = Path(style_path).stem
                
                print(f"\n{'='*70}")
                print(f"  Processing: {c_name} + {s_name}")
                print(f"{'='*70}")
                
                f_c = enc(content)['relu4_1']
                f_s = enc(style)['relu4_1']
                
                base_name = f"{c_name}_{s_name}_{ckpt_name}"
                
                print("\n  [1/6] Content Reconstruction (Autoencoding)")
                content_recon = dec(f_c)
                recon_path = output_dir / f"{base_name}_1_content_recon.jpg"
                save_image(content_recon, recon_path)
                
                style_recon = dec(f_s)
                style_recon_path = output_dir / f"{base_name}_2_style_recon.jpg"
                save_image(style_recon, style_recon_path)
                
                f_t, f_whitened = wct(f_c, f_s, alpha=1.0, return_whitened=True)
                
                whitened_img = dec(f_whitened)
                whitened_img_clipped = whitened_img.clamp(0, 1)
                whitened_path = output_dir / f"{base_name}_3_whitened.jpg"
                save_image(whitened_img_clipped, whitened_path)
                
                for alpha in [0.25, 0.5, 0.75, 1.0]:
                    count += 1
                    
                    f_t_alpha = wct(f_c, f_s, alpha=alpha)
                    output = dec(f_t_alpha)
                    out_name = f"{base_name}_4_stylized_alpha{alpha:.2f}.jpg"
                    save_image(output, output_dir / out_name)
                

    
    
    test_img_path = content_images[0] if os.path.exists(content_images[0]) else style_images[0]
    
    with torch.no_grad():
        img = load_image(test_img_path).to(device)
        feats = enc(img)['relu4_1']
        recon = dec(feats)
        
        if recon.shape != img.shape:
            recon = F.interpolate(recon, size=img.shape[2:], mode='bilinear', align_corners=False)
        
        pp_loss = F.mse_loss(recon, img).item()
        recon_feats = enc(recon)['relu4_1']
        feat_loss = F.mse_loss(recon_feats, feats).item()
    
    print(f"Per-pixel loss:  {pp_loss:.6f}")
    print(f"Feature loss:    {feat_loss:.6f}")
    
    


if __name__ == '__main__':
    import sys
    
    ckpt_pattern = 'checkpoints/decoder_relu4_1_improved*.pth'
    import glob
    checkpoints = sorted(glob.glob(ckpt_pattern), key=os.path.getmtime, reverse=True)
    
    if not checkpoints:
        print("No checkpoints found!")
        sys.exit(1)
    
    latest = checkpoints[0]
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    test_checkpoint(latest, device=device)
