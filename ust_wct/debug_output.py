import torch
import torchvision.transforms as T
from PIL import Image

from ust_wct.decoder import load_decoder
from ust_wct.encoder import VGGEncoder

encoder = VGGEncoder(require_grad=False).eval()
decoder = load_decoder("checkpoints/decoder_r41_no_norm.pth", in_channels=512, map_location='cpu')
decoder.eval()

img = Image.open("content/golden_gate.jpg").convert("RGB")
img.thumbnail((512, 512))
img_tensor = T.ToTensor()(img).unsqueeze(0)

with torch.no_grad():
    feats, _ = encoder.encode_to(img_tensor, "relu4_1")
    
    output = decoder(feats)
    
    if torch.isnan(output).any():
        print("ERROR: Decoder output contains NaN!")
    elif (output == 0).all():
        print("ERROR: Decoder output is all zeros!")
    else:
        print(" Decoder output looks valid")

print("\n=== Test 2: WCT Transform ===")
from ust_wct.wct import wct

style_img = Image.open("style/style.png").convert("RGB")
style_img.thumbnail((512, 512))
style_tensor = T.ToTensor()(style_img).unsqueeze(0)

with torch.no_grad():
    content_feats, _ = encoder.encode_to(img_tensor, "relu4_1")
    style_feats, _ = encoder.encode_to(style_tensor, "relu4_1")
    
    print(f"Content features: [{content_feats.min():.3f}, {content_feats.max():.3f}]")
    print(f"Style features: [{style_feats.min():.3f}, {style_feats.max():.3f}]")
    
    transformed = wct(content_feats, style_feats, alpha=1.0)
    
    if torch.isnan(transformed).any():
        print("ERROR: WCT output contains NaN!")
    elif (transformed == 0).all():
        print("ERROR: WCT output is all zeros!")
    else:
        print(" WCT output looks valid")
    
    final_output = decoder(transformed)

