import torch
import torch.nn.functional as F
import click

from .encoder import VGGEncoder
from .decoder import load_decoder
from .cli import load_image
from .wct import wct, _batch_covariance

@click.command()
@click.option("--content", "content_path", type=click.Path(exists=True), required=True, help="Path to content image")
@click.option("--style", "style_path", type=click.Path(exists=True), required=True, help="Path to style image")
@click.option("--layer", "target_layer", type=click.Choice(["relu1_1","relu2_1","relu3_1","relu4_1","relu5_1"]), default="relu4_1", show_default=True)
@click.option("--device", default="cuda", type=click.Choice(["cpu", "cuda"]), show_default=True)
def main(content_path, style_path, target_layer, device):
    device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")

    c = load_image(content_path, size=None).to(device)
    s = load_image(style_path, size=None).to(device)

    enc = VGGEncoder(require_grad=False, use_pretrained_ust=True,
                    pretrained_path='models/vgg_normalised_conv4_1.pth').to(device).eval()


    with torch.no_grad():
        f_c_dict = enc(c)
        f_c = f_c_dict[target_layer]
        f_s_dict = enc(s)
        f_s = f_s_dict[target_layer]
        
        f_t = wct(f_c, f_s, alpha=1.0)
        
        _mean_s, cov_s = _batch_covariance(f_s)
        
        _mean_t, cov_t = _batch_covariance(f_t)

        covariance_difference = F.l1_loss(cov_t, cov_s)

    print("\n--- WCT Test Results ---")
    print(f"Target Style Covariance Norm: {torch.norm(cov_s):.6f}")
    print(f"Output Feature Covariance Norm: {torch.norm(cov_t):.6f}")
    print(f"Covariance Difference (L1 Loss): {covariance_difference.item():.10f}")
    
    if covariance_difference.item() < 1e-4:
        print("\nSUCCESS: Output covariance successfully matches style covariance.")
    else:
        print("\nFAILURE: Output covariance does not match style covariance.")


if __name__ == "__main__":
    main()