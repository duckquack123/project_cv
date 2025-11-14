
import torch
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image
import sys

from ust_wct.encoder import VGGEncoder
from ust_wct.decoder import load_decoder
from ust_wct.wct import wct


def visualize_whitening(content_path, style_path, layer="relu4_1", 
                       decoder_path="checkpoints/decoder_r41.pth", alpha=0.8):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    prep = T.Compose([T.Resize(512), T.CenterCrop(512), T.ToTensor()])
    
    content_img = Image.open(content_path).convert("RGB")
    content = prep(content_img).unsqueeze(0).to(device)
    
    style_img = Image.open(style_path).convert("RGB")
    style = prep(style_img).unsqueeze(0).to(device)
    
    
    encoder = VGGEncoder(require_grad=False, use_pretrained_ust=True,
                        pretrained_path='models/vgg_normalised_conv4_1.pth').to(device).eval()
    
    layer_channels = {"relu1_1": 64, "relu2_1": 128, "relu3_1": 256, 
                     "relu4_1": 512, "relu5_1": 512}
    decoder = load_decoder(decoder_path, in_channels=layer_channels[layer], 
                          map_location=str(device)).to(device).eval()
    
    with torch.no_grad():
        content_feats_dict = encoder(content)
        content_feats = content_feats_dict[layer]
        style_feats_dict = encoder(style)
        style_feats = style_feats_dict[layer]
        
        
        content_recon = decoder(content_feats)
        save_image(content_recon.clamp(0, 1), "viz_01_content_recon.jpg")
        
        transformed, whitened = wct(content_feats, style_feats, alpha=alpha, return_whitened=True)
        
        
        whitened_recon = decoder(whitened)
        save_image(whitened_recon.clamp(0, 1), "viz_02_whitened.jpg")
        
        stylized = decoder(transformed)
        save_image(stylized.clamp(0, 1), "viz_03_stylized.jpg")
        
        print("\n=== Transformation Pipeline ===")
        print("1. viz_01_content_recon.jpg  - Original content (encode → decode)")
        print("3. viz_03_stylized.jpg       - After coloring with style")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Visualize WCT whitening transformation")
    parser.add_argument("--content", required=True, help="Content image path")
    parser.add_argument("--style", required=True, help="Style image path")
    parser.add_argument("--layer", default="relu4_1", choices=["relu1_1", "relu2_1", "relu3_1", "relu4_1", "relu5_1"])
    parser.add_argument("--decoder", required=True, help="Decoder checkpoint path")
    parser.add_argument("--alpha", type=float, default=0.8, help="Style strength")
    
    args = parser.parse_args()
    visualize_whitening(args.content, args.style, args.layer, args.decoder, args.alpha)
