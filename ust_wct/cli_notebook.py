
import os
import torch
import click
from PIL import Image
import torchvision.transforms as T

from .encoder import VGGEncoder
from .decoder_notebook import NotebookDecoder
from .wct import wct
from .pipeline import stylize_multi_level


def load_image(path: str, size: int = None):
    img = Image.open(path).convert("RGB")
    if size is not None:
        img.thumbnail((size, size), Image.LANCZOS)
    
    tfm = T.ToTensor()
    return tfm(img).unsqueeze(0)


def save_image(t: torch.Tensor, path: str):
    x = t.clamp(0, 1)
    x = T.ToPILImage()(x.squeeze(0).cpu())
    x.save(path)


def load_notebook_decoder(checkpoint_path: str, layer: str, device):
    dec = NotebookDecoder(level=layer).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        dec.load_state_dict(checkpoint['state_dict'])
    else:
        dec.load_state_dict(checkpoint)
    
    return dec.eval()


@click.command()
@click.option("--content", "content_path", type=click.Path(exists=True), required=True, help="Path to content image")
@click.option("--style", "style_path", type=click.Path(exists=True), required=True, help="Path to style image")
@click.option("--output", "output_path", type=click.Path(), required=True, help="Path to save output image")
@click.option("--alpha", default=1.0, show_default=True, help="Style strength [0,1]")
@click.option("--device", default="cpu", type=click.Choice(["cpu", "cuda"]), show_default=True)
@click.option("--size", default=512, type=int, help="Max dimension for images (maintains aspect ratio)")
@click.option("--decoder-checkpoint", default=None, type=click.Path(exists=True), help="Decoder .pth path (single-level)")
@click.option("--target-layer", default="relu4_1", type=click.Choice(["relu1_1","relu2_1","relu3_1","relu4_1","relu5_1"]), show_default=True)
@click.option("--multi-level", is_flag=True, help="Run cascaded multi-level WCT (relu5_1 -> relu1_1)")
@click.option("--decoder-r11", default=None, type=click.Path(exists=True), help="Decoder for relu1_1")
@click.option("--decoder-r21", default=None, type=click.Path(exists=True), help="Decoder for relu2_1")
@click.option("--decoder-r31", default=None, type=click.Path(exists=True), help="Decoder for relu3_1")
@click.option("--decoder-r41", default=None, type=click.Path(exists=True), help="Decoder for relu4_1")
@click.option("--decoder-r51", default=None, type=click.Path(exists=True), help="Decoder for relu5_1")
@click.option("--visualize", is_flag=True, help="Enable comprehensive visualization mode (saves intermediate steps)")
def main(content_path, style_path, output_path, alpha, device, size, decoder_checkpoint, 
         target_layer, multi_level, decoder_r11, decoder_r21, decoder_r31, decoder_r41, decoder_r51, visualize):
    device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    print(f"Decoder: NotebookDecoder (ipynb architecture)")

    c = load_image(content_path, size=size).to(device)
    s = load_image(style_path, size=size).to(device)

    if multi_level:
        ckpt_map = {}
        if decoder_r51:
            ckpt_map["relu5_1"] = decoder_r51
        if decoder_r41:
            ckpt_map["relu4_1"] = decoder_r41
        if decoder_r31:
            ckpt_map["relu3_1"] = decoder_r31
        if decoder_r21:
            ckpt_map["relu2_1"] = decoder_r21
        if decoder_r11:
            ckpt_map["relu1_1"] = decoder_r11
        
        if not ckpt_map:
            print("Error: No decoder checkpoints provided for multi-level mode!")
            return
        
        print(f"Running multi-level stylization with layers: {list(ckpt_map.keys())}")
        alphas = {lvl: alpha for lvl in ckpt_map.keys()}
        
        out = stylize_multi_level_notebook(c, s, device=device, alphas=alphas, decoder_ckpts=ckpt_map)
    else:
        if not decoder_checkpoint:
            print("Error: --decoder-checkpoint required for single-level mode!")
            return
        
        print(f"Running single-level stylization at {target_layer}")
        enc = VGGEncoder(require_grad=False).to(device).eval()
        dec = load_notebook_decoder(decoder_checkpoint, target_layer, device)
        
        with torch.no_grad():
            f_c, _ = enc.encode_to(c, target_layer)
            f_s, _ = enc.encode_to(s, target_layer)
            
            if visualize:
                print("\n" + "="*70)
                print("COMPREHENSIVE WCT VISUALIZATION MODE - NotebookDecoder")
                print("="*70)
                
                output_dir = os.path.dirname(output_path) or "."
                base_name = os.path.splitext(os.path.basename(output_path))[0]
                
                print("\n[1/6] Content Reconstruction (Autoencode)")
                content_recon = dec(f_c)
                recon_path = os.path.join(output_dir, f"{base_name}_1_content_recon.jpg")
                save_image(content_recon, recon_path)
                print(f"   Saved: {recon_path}")
                
                print("\n[2/6] Style Reconstruction")
                style_recon = dec(f_s)
                style_recon_path = os.path.join(output_dir, f"{base_name}_2_style_recon.jpg")
                save_image(style_recon, style_recon_path)
                print(f"   Saved: {style_recon_path}")
                
                print("\n[3/6] WCT Transform (with whitening)")
                f_t, f_whitened = wct(f_c, f_s, alpha=alpha, return_whitened=True)
                
                print(f"  Feature statistics:")
                
                whitened_img = dec(f_whitened)
                whitened_img_clipped = whitened_img.clamp(0, 1)
                
                whitened_path = os.path.join(output_dir, f"{base_name}_3_whitened.jpg")
                save_image(whitened_img_clipped, whitened_path)
                print(f"  Note: Some white spots expected (decoder trained on positive ReLU features)")

                
                print("\n[5/6] Covariance Analysis")
                from .wct import compute_covariance_stats
                c_stats, s_stats, t_stats = compute_covariance_stats(f_c, f_s, f_t, f_whitened)
                
                print(f"\n  Content Covariance:")
                print(f"    Trace (sum of eigenvalues): {c_stats['trace']:.4f}")
                print(f"    Condition number: {c_stats['condition']:.2e}")
                
                print(f"\n  Style Covariance:")
                print(f"    Trace: {s_stats['trace']:.4f}")
                print(f"    Condition number: {s_stats['condition']:.2e}")
                
                print(f"    Note: Should be close to 1.0 (normalized variance)")
                
                print(f"\n  Transformed (After Coloring):")
                print(f"    Trace: {t_stats['trace']:.4f}")
                
                print("\n[6/6] Final Stylized Output")
                out = dec(f_t)
            else:
                f_t = wct(f_c, f_s, alpha=alpha)
                out = dec(f_t)
    
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    save_image(out, output_path)
    print(f"\n Final stylized image saved to: {output_path}")
    
    if visualize and not multi_level:
        print("\n" + "="*70)
        print("VISUALIZATION SUMMARY - NotebookDecoder")
        print("="*70)
        print(f"\n  Generated files:")
        print(f"    {base_name}_1_content_recon.jpg  - Content reconstruction")
        print(f"    {base_name}_2_style_recon.jpg    - Style reconstruction")
        print(f"    {output_path}                    - Final stylized output")
        print(f"\n  WCT Process:")
        print(f"    1. Extract content & style features from VGG19 at {target_layer}")
        print(f"    2. Whiten content features (remove correlation, normalize variance)")
        print(f"       → Features centered at 0 with eigenvalues ~1.0")
        print(f"    3. Color with style covariance (apply style correlation structure)")
        print(f"    5. Decode to RGB image using NotebookDecoder")
        print(f"\n  Covariance Transfer:")
        print(f"    Content eigenvalues → ~1.0 (whitening) → Style eigenvalues (coloring)")
        print("="*70 + "\n")


def stylize_multi_level_notebook(content, style, device, alphas, decoder_ckpts):
    enc = VGGEncoder(require_grad=False).to(device).eval()
    
    all_layers = ["relu5_1", "relu4_1", "relu3_1", "relu2_1", "relu1_1"]
    layers_to_use = [lvl for lvl in all_layers if lvl in decoder_ckpts]
    
    print(f"Multi-level cascade: {' → '.join(layers_to_use)}")
    
    current = content
    
    with torch.no_grad():
        for i, layer in enumerate(layers_to_use):
            print(f"\n[Level {i+1}/{len(layers_to_use)}] Processing {layer}...")
            
            dec = load_notebook_decoder(decoder_ckpts[layer], layer, device)
            
            f_c, _ = enc.encode_to(current, layer)
            f_s, _ = enc.encode_to(style, layer)
            
            alpha_val = alphas.get(layer, 1.0)
            f_t = wct(f_c, f_s, alpha=alpha_val)
            
            current = dec(f_t)
    
    return current


if __name__ == "__main__":
    main()
