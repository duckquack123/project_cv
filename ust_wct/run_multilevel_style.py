
import torch
from ust_wct.pipeline import stylize_multi_level
from ust_wct.cli import load_image, save_image
import sys

def main():
    if len(sys.argv) < 3:
        print("Example: python run_multilevel_style.py content/golden_gate.jpg style/style.png outputs/multi_level.jpg 0.8")
        sys.exit(1)
    
    content_path = sys.argv[1]
    style_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "outputs/multi_level_output.jpg"
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    content = load_image(content_path, size=512).to(device)
    style = load_image(style_path, size=512).to(device)
    
    decoder_ckpts = {
        "relu5_1": "checkpoints/decoder_r51_refined_jahanvi.pth",
        "relu4_1": "checkpoints/decoder_r41_complex.pth",
        "relu3_1": "checkpoints/decoder_r31.pth",
        "relu2_1": "checkpoints/decoder_r21_refined.pth",
        "relu1_1": "checkpoints/decoder_r11.pth",
    }
    
    alphas = {
        "relu5_1": alpha,
        "relu4_1": alpha,
        "relu3_1": alpha,
        "relu2_1": alpha,
        "relu1_1": alpha,
    }
    
    print(f"\n{'='*70}")
    print("MULTI-LEVEL STYLE TRANSFER")
    print(f"{'='*70}")
    print(f"Levels: {list(decoder_ckpts.keys())}")
    print(f"{'='*70}\n")
    
    with torch.no_grad():
        stylized = stylize_multi_level(
            content=content,
            style=style,
            device=device,
            alphas=alphas,
            decoder_ckpts=decoder_ckpts
        )
    
    save_image(stylized, output_path)
    print(f"\n Multi-level stylized image saved to: {output_path}")

if __name__ == "__main__":
    main()
