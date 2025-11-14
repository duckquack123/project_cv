import os
import torch
import click
from PIL import Image

from .encoder import VGGEncoder
from .decoder import load_decoder
from .cli import load_image, save_image

LAYER_CHANNELS = {"relu1_1":64, "relu2_1":128, "relu3_1":256, "relu4_1":512, "relu5_1":512}

@click.command()
@click.option("--content", "content_path", type=click.Path(exists=True), required=True, help="Path to content image")
@click.option("--decoder", "decoder_path", type=click.Path(exists=True), required=True, help="Path to the trained .pth file for the decoder")
@click.option("--layer", "target_layer", type=click.Choice(["relu1_1","relu2_1","relu3_1","relu4_1","relu5_1"]), default="relu4_1", show_default=True)
@click.option("--output", "output_path", type=click.Path(), required=True, help="Path to save output image")
@click.option("--device", default="cuda", type=click.Choice(["cpu", "cuda"]), show_default=True)
def main(content_path, decoder_path, target_layer, output_path, device):
    device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")

    c = load_image(content_path, size=None).to(device)

    layer_map = {'relu1_1': 'conv1_1', 'relu2_1': 'conv2_1', 'relu3_1': 'conv3_1', 
                 'relu4_1': 'conv4_1', 'relu5_1': 'conv5_1'}
    conv_layer = layer_map.get(target_layer, target_layer)
    
    enc = VGGEncoder(require_grad=False, use_pretrained_ust=True,
                     pretrained_path=f'models/vgg_normalised_{conv_layer}.pth').to(device).eval()
    print(f" Loaded pretrained UST VGG encoder")
    
    in_ch = LAYER_CHANNELS[target_layer]
    dec = load_decoder(decoder_path, in_channels=in_ch, map_location=device)
    dec = dec.to(device).eval()


    with torch.no_grad():
        f_dict = enc(c)
        f_c = f_dict[target_layer]
        
        reconstructed_image = dec(f_c)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    save_image(reconstructed_image, output_path)
    print(f"Saved reconstructed image to {output_path}")


if __name__ == "__main__":
    main()