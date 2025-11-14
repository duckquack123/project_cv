import torch
from typing import List, Dict, Optional

from .encoder import VGGEncoder
from .decoder import load_decoder, SimpleDecoder
from .wct import wct


LAYER_CHANNELS: Dict[str, int] = {"relu1_1":64, "relu2_1":128, "relu3_1":256, "relu4_1":512, "relu5_1":512}


@torch.no_grad()
def stylize_single_level(
    encoder: VGGEncoder,
    decoder: torch.nn.Module,
    content_image: torch.Tensor, 
    style_features: torch.Tensor,
    target_layer: str,
    alpha: float = 1.0,
) -> torch.Tensor:
    

    f_c, _ = encoder.encode_to(content_image, target_layer)
    
    f_t = wct(f_c, style_features, alpha=alpha)
    
    
    out = decoder(f_t)
    return out


@torch.no_grad()
def stylize_multi_level(
    content: torch.Tensor,
    style: torch.Tensor,
    device: torch.device,
    alphas: Optional[Dict[str, float]] = None,
    decoder_ckpts: Optional[Dict[str, Optional[str]]] = None,
    levels: Optional[List[str]] = None,
) -> torch.Tensor:
   
    DEFAULT_LEVELS = ["relu5_1", "relu4_1", "relu3_1", "relu2_1", "relu1_1"]
    
    if levels is None:
        if decoder_ckpts:
            levels = [lvl for lvl in DEFAULT_LEVELS if lvl in decoder_ckpts]
        else:
            print("Warning: No checkpoints provided, running with default levels.")
            levels = DEFAULT_LEVELS
    
    if not levels:
        print("Error: No valid checkpoint levels provided. Returning original content.")
        return content
    
    print(f"Running multi-level stylization for levels: {levels}")
    
    if alphas is None:
        alphas = {l: 1.0 for l in levels}
    if decoder_ckpts is None:
        decoder_ckpts = {l: None for l in levels}

    encoder = VGGEncoder().to(device).eval()

    print("Pre-extracting style features...")
    style_features_all = encoder(style)
    style_features_map = {lvl: style_features_all[lvl] for lvl in levels}

    out = content
    for lvl in levels:
        in_ch = LAYER_CHANNELS[lvl]
        
        checkpoint_path = decoder_ckpts.get(lvl)
        if not checkpoint_path:
            continue
            
        dec = load_decoder(checkpoint_path, in_channels=in_ch, map_location=device)
        dec = dec.to(device).eval()

        f_s_level = style_features_map[lvl]

        out = stylize_single_level(
            encoder, dec, out, f_s_level, lvl, alpha=alphas.get(lvl, 1.0)
        )
        
    print("Multi-level stylization complete.")
    return out