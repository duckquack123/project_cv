
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as T
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ust_wct'))

from encoder import VGGEncoder
from decoder import SimpleDecoder
from wct import wct


class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    encoder_path = 'models/vgg_normalised_conv4_1.pth'
    decoder_path = 'checkpoints/decoder_relu4_1_improved_BEST.pth'


class StyleTransferSingleLevel(nn.Module):
    def __init__(self, config):
        super(StyleTransferSingleLevel, self).__init__()
        self.config = config
        
        self.encoder = VGGEncoder(require_grad=False, use_pretrained_ust=True,
                                  pretrained_path=config.encoder_path)
        
        from decoder_improved import ImprovedDecoder
        self.decoder = ImprovedDecoder(level='relu4_1')
        
        self._load_weights_()
    
    def forward(self, content_img, style_img, alpha=0.6):
        content_features = self.encoder(content_img)['relu4_1']
        style_features = self.encoder(style_img)['relu4_1']
        
        transformed = wct(content_features, style_features, alpha=alpha)
        
        output = self.decoder(transformed)
        
        return output
    
    def _load_weights_(self):
        config = self.config
        
        
        if not os.path.exists(config.decoder_path):
            raise FileNotFoundError(f"Decoder file not found: {config.decoder_path}")
        
        decoder_state = torch.load(config.decoder_path, map_location=config.device, weights_only=False)
        self.decoder.load_state_dict(decoder_state)
        
        self.to(config.device)
        print("   Model ready!")


def load_image(path, size=512):
    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    return T.ToTensor()(img).unsqueeze(0)


def save_image(tensor, path):
    img = tensor.clamp(0, 1).squeeze(0).cpu()
    img = T.ToPILImage()(img)
    img.save(path)


def main():
    if len(sys.argv) < 3:
        print("Example: python test_my_decoder.py deep-transfer/inputs/contents/in1.jpg deep-transfer/inputs/styles/brick.jpg outputs/my_result.jpg 0.6")
        sys.exit(1)
    
    content_path = sys.argv[1]
    style_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "outputs/my_decoder_output.jpg"
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
    
    config = Config()
    print(f"Using OUR trained decoder: {config.decoder_path}")
    
    content = load_image(content_path).to(config.device)
    style = load_image(style_path).to(config.device)
    
    print("Initializing model with our trained decoder...")
    model = StyleTransferSingleLevel(config).to(config.device).eval()
    
    print("Running single-level WCT at relu4_1...")
    with torch.no_grad():
        output = model(content, style, alpha=alpha)
    
    save_image(output, output_path)
    print(f"\n Stylized image saved to: {output_path}")


if __name__ == "__main__":
    main()
