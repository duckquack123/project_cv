
import os
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import click

from .encoder import VGGEncoder
from .decoder_notebook import NotebookDecoder
from .wct import wct
from .adain import adain_transfer


def load_image(path, size=None):
    img = Image.open(path).convert('RGB')
    
    if size:
        img = img.resize((size, size), Image.LANCZOS)
    
    transform = T.Compose([
        T.ToTensor()
    ])
    
    return transform(img).unsqueeze(0)


def save_image(tensor, path):
    img = tensor.squeeze(0).clamp(0, 1)
    img = T.ToPILImage()(img)
    
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    img.save(path)
    print(f"Saved: {path}")


def load_notebook_decoder(checkpoint_path, layer, device):
    dec = NotebookDecoder(level=layer).to(device)
    
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        dec.load_state_dict(state['state_dict'])
    else:
        dec.load_state_dict(state)
    
    dec.eval()
    return dec


def stylize_single_level(content_img, style_img, encoder, decoder, layer, method='wct', alpha=1.0, device='cuda'):
    content_img = content_img.to(device)
    style_img = style_img.to(device)
    
    with torch.no_grad():
        content_feats = encoder(content_img)
        style_feats = encoder(style_img)
        
        content_feat = content_feats[layer]
        style_feat = style_feats[layer]
        
        if method == 'wct':
            stylized_feat = wct(content_feat, style_feat, alpha=alpha)
        elif method == 'adain':
            stylized_feat = adain_transfer(content_feat, style_feat, alpha=alpha)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        output = decoder(stylized_feat)
        
        if output.shape[2:] != content_img.shape[2:]:
            output = F.interpolate(output, size=content_img.shape[2:], 
                                 mode='bilinear', align_corners=False)
    
    return output


def stylize_multi_level(content_img, style_img, encoder, decoders, method='wct', alpha=1.0, device='cuda'):
    layers = ['relu5_1', 'relu4_1', 'relu3_1', 'relu2_1', 'relu1_1']
    
    current = content_img.to(device)
    
    for layer in layers:
        if layer not in decoders:
            continue
        
        print(f"  Processing {layer}...")
        
        with torch.no_grad():
            current_feats = encoder(current)
            style_feats = encoder(style_img.to(device))
            
            current_feat = current_feats[layer]
            style_feat = style_feats[layer]
            
            if method == 'wct':
                stylized_feat = wct(current_feat, style_feat, alpha=alpha)
            else:
                stylized_feat = adain_transfer(current_feat, style_feat, alpha=alpha)
            
            current = decoders[layer](stylized_feat)
            
            if current.shape[2:] != content_img.shape[2:]:
                current = F.interpolate(current, size=content_img.shape[2:],
                                      mode='bilinear', align_corners=False)
    
    return current


@click.command()
@click.option('--content', type=click.Path(exists=True), required=True, help='Content image path')
@click.option('--style', type=click.Path(exists=True), required=True, help='Style image path')
@click.option('--output', type=click.Path(), required=True, help='Output image path')
@click.option('--method', type=click.Choice(['wct', 'adain']), default='adain', show_default=True, 
              help='Style transfer method (adain is faster and often better)')
@click.option('--alpha', type=float, default=1.0, show_default=True, help='Style strength (0-1)')
@click.option('--size', type=int, default=512, show_default=True, help='Image size (0 = original)')
@click.option('--device', default='cuda', show_default=True, help='Device (cuda/cpu)')
@click.option('--multi-level', is_flag=True, help='Use multi-level style transfer (slower but better)')
@click.option('--target-layer', type=click.Choice(['relu1_1','relu2_1','relu3_1','relu4_1','relu5_1']), 
              default='relu4_1', show_default=True, help='Target layer for single-level transfer')
@click.option('--decoder-checkpoint', type=click.Path(exists=True), help='Decoder checkpoint (for single-level)')
@click.option('--decoder-r11', type=click.Path(exists=True), help='Decoder for relu1_1 (multi-level)')
@click.option('--decoder-r21', type=click.Path(exists=True), help='Decoder for relu2_1 (multi-level)')
@click.option('--decoder-r31', type=click.Path(exists=True), help='Decoder for relu3_1 (multi-level)')
@click.option('--decoder-r41', type=click.Path(exists=True), help='Decoder for relu4_1 (multi-level)')
@click.option('--decoder-r51', type=click.Path(exists=True), help='Decoder for relu5_1 (multi-level)')
def main(content, style, output, method, alpha, size, device, multi_level, target_layer,
         decoder_checkpoint, decoder_r11, decoder_r21, decoder_r31, decoder_r41, decoder_r51):
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    content_img = load_image(content, size=size if size > 0 else None)
    style_img = load_image(style, size=size if size > 0 else None)
    
    layer_map = {'relu1_1': 'conv1_1', 'relu2_1': 'conv2_1', 'relu3_1': 'conv3_1', 
                 'relu4_1': 'conv4_1', 'relu5_1': 'conv5_1'}
    conv_layer = layer_map.get(target_layer, target_layer)
    
    encoder = VGGEncoder(require_grad=False, use_pretrained_ust=True,
                         pretrained_path=f'models/vgg_normalised_{conv_layer}.pth').to(device).eval()
    
    if multi_level:
        print("Multi-level style transfer...")
        
        decoders = {}
        decoder_paths = {
            'relu1_1': decoder_r11,
            'relu2_1': decoder_r21,
            'relu3_1': decoder_r31,
            'relu4_1': decoder_r41,
            'relu5_1': decoder_r51,
        }
        
        for layer, path in decoder_paths.items():
            if path:
                print(f"  Loading decoder for {layer}...")
                decoders[layer] = load_notebook_decoder(path, layer, device)
        
        if not decoders:
            raise ValueError("No decoders provided for multi-level transfer!")
        
        output_img = stylize_multi_level(content_img, style_img, encoder, decoders, 
                                        method=method, alpha=alpha, device=device)
    else:
        if not decoder_checkpoint:
            raise ValueError("--decoder-checkpoint required for single-level transfer!")
        
        print(f"Single-level style transfer at {target_layer}...")
        decoder = load_notebook_decoder(decoder_checkpoint, target_layer, device)
        
        output_img = stylize_single_level(content_img, style_img, encoder, decoder, 
                                          target_layer, method=method, alpha=alpha, device=device)
    
    print("Saving output...")
    save_image(output_img, output)


if __name__ == '__main__':
    main()
