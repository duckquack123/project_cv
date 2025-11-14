
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as T
import sys
import os


class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    models_dir = 'models'
    
    encoder_files = {
        'relu1_1': 'vgg_normalised_conv1_1.pth',
        'relu2_1': 'vgg_normalised_conv2_1.pth',
        'relu3_1': 'vgg_normalised_conv3_1.pth',
        'relu4_1': 'vgg_normalised_conv4_1.pth',
        'relu5_1': 'vgg_normalised_conv5_1.pth',
    }
    
    decoder_files = {
        'relu1_1': 'feature_invertor_conv1_1.pth',
        'relu2_1': 'feature_invertor_conv2_1.pth',
        'relu3_1': 'feature_invertor_conv3_1.pth',
        'relu4_1': 'feature_invertor_conv4_1.pth',
        'relu5_1': 'feature_invertor_conv5_1.pth',
    }



vgg_encoder_conv1_1 = nn.Sequential(
    nn.Conv2d(3, 3, (1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3, 64, (3, 3)),
    nn.ReLU(),
)

vgg_encoder_conv2_1 = nn.Sequential(
    nn.Conv2d(3, 3, (1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 128, (3, 3)),
    nn.ReLU(),
)

vgg_encoder_conv3_1 = nn.Sequential(
    nn.Conv2d(3, 3, (1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 128, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 256, (3, 3)),
    nn.ReLU(),
)

vgg_encoder_conv4_1 = nn.Sequential(
    nn.Conv2d(3, 3, (1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 128, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 512, (3, 3)),
    nn.ReLU(),
)

vgg_encoder_conv5_1 = nn.Sequential(
    nn.Conv2d(3, 3, (1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 128, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 512, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),
    nn.MaxPool2d((2, 2), (2, 2), (0, 0)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),
)


vgg_decoder_conv1_1 = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 3, (3, 3)),
)

vgg_decoder_conv2_1 = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 64, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 3, (3, 3)),
)

vgg_decoder_conv3_1 = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 128, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 64, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 3, (3, 3)),
)

vgg_decoder_conv4_1 = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 256, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 128, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 64, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 3, (3, 3)),
)

vgg_decoder_conv5_1 = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 256, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 128, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 64, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 3, (3, 3)),
)



class StyleTransfer(nn.Module):
    def __init__(self, config):
        super(StyleTransfer, self).__init__()
        self.config = config
        
        self.encoder1 = vgg_encoder_conv1_1
        self.encoder2 = vgg_encoder_conv2_1
        self.encoder3 = vgg_encoder_conv3_1
        self.encoder4 = vgg_encoder_conv4_1
        self.encoder5 = vgg_encoder_conv5_1
        
        self.decoder1 = vgg_decoder_conv1_1
        self.decoder2 = vgg_decoder_conv2_1
        self.decoder3 = vgg_decoder_conv3_1
        self.decoder4 = vgg_decoder_conv4_1
        self.decoder5 = vgg_decoder_conv5_1
        
        self._load_weights_()
    
    def forward(self, content_img, style_img, alpha=0.6):
        sF5 = self.encoder5(style_img)
        cF5 = self.encoder5(content_img)
        csF5 = self.whiten_and_color_transform(cF5, sF5, alpha)
        Im5 = self.decoder5(csF5)

        sF4 = self.encoder4(style_img)
        cF4 = self.encoder4(Im5)
        csF4 = self.whiten_and_color_transform(cF4, sF4, alpha)
        Im4 = self.decoder4(csF4)

        sF3 = self.encoder3(style_img)
        cF3 = self.encoder3(Im4)
        csF3 = self.whiten_and_color_transform(cF3, sF3, alpha)
        Im3 = self.decoder3(csF3)

        sF2 = self.encoder2(style_img)
        cF2 = self.encoder2(Im3)
        csF2 = self.whiten_and_color_transform(cF2, sF2, alpha)
        Im2 = self.decoder2(csF2)

        sF1 = self.encoder1(style_img)
        cF1 = self.encoder1(Im2)
        csF1 = self.whiten_and_color_transform(cF1, sF1, alpha)
        Im1 = self.decoder1(csF1)

        return Im1
    
    def whiten_and_color_transform(self, content_features, style_features, alpha):
        content_features = content_features.double()
        style_features = style_features.double()
        feature_shape = content_features.size()
        B, C, H, W = feature_shape
        
        content_features = content_features.view(C, -1)
        style_features = style_features.view(C, -1)

        whitened_features = self.get_whitened_features(content_features)
        
        colored_features = self.get_colored_features(style_features, whitened_features)

        transformed_features = colored_features.view(feature_shape)
        transformed_features = alpha * transformed_features + (1.0 - alpha) * content_features.view(feature_shape)

        return transformed_features.float()
    
    def get_whitened_features(self, content_features):
        feature_shape = content_features.size()
        
        c_mean = torch.mean(content_features, dim=1, keepdims=True)
        c_mean = c_mean.expand_as(content_features)
        content_features = content_features - c_mean
        
        content_conv = torch.mm(content_features, content_features.t()).div(feature_shape[1] - 1)
        c_u, c_e, c_v = torch.svd(content_conv, some=False)
        
        k_c = feature_shape[0]
        for i in range(feature_shape[0]):
            if c_e[i] < 0.00001:
                k_c = i
                break
        
        c_d = (c_e[0:k_c]).pow(-0.5)
        step1 = torch.mm(c_v[:, 0:k_c], torch.diag(c_d))
        step2 = torch.mm(step1, (c_v[:, 0:k_c].t()))
        whiten_cF = torch.mm(step2, content_features)
        
        return whiten_cF
    
    def get_colored_features(self, style_features, whitened_features):
        feature_shape = style_features.size()
        
        s_mean = torch.mean(style_features, dim=1, keepdims=True)
        s_mean_expanded = s_mean.expand_as(style_features)
        style_features = style_features - s_mean_expanded
        
        styleConv = torch.mm(style_features, style_features.t()).div(feature_shape[1] - 1)
        s_u, s_e, s_v = torch.svd(styleConv, some=False)
        
        k_s = feature_shape[0]
        for i in range(feature_shape[0]):
            if s_e[i] < 0.00001:
                k_s = i
                break
        
        s_d = (s_e[0:k_s]).pow(0.5)
        colored_features = torch.mm(torch.mm(torch.mm(s_v[:, 0:k_s], torch.diag(s_d)), (s_v[:, 0:k_s].t())), whitened_features)
        
        colored_features = colored_features + s_mean
        
        return colored_features
    
    def _load_weights_(self):
        config = self.config
        
        if not os.path.exists(config.models_dir):
            raise FileNotFoundError(f"Models directory '{config.models_dir}' not found. Please ensure pretrained models are in this directory.")
        
        for level in ['relu1_1', 'relu2_1', 'relu3_1', 'relu4_1', 'relu5_1']:
            encoder = getattr(self, f'encoder{level.split("_")[0][-1]}')
            encoder_path = os.path.join(config.models_dir, config.encoder_files[level])
            
            if not os.path.exists(encoder_path):
                raise FileNotFoundError(f"Encoder file not found: {encoder_path}")
            
            try:
                state = torch.load(encoder_path, map_location=config.device, weights_only=True)
                encoder.load_state_dict(state, strict=False)
            except Exception as e:
                print(f"     encoder{level.split('_')[0][-1]} ({level}) failed: {e}")
                raise
        
        for level in ['relu1_1', 'relu2_1', 'relu3_1', 'relu4_1', 'relu5_1']:
            decoder = getattr(self, f'decoder{level.split("_")[0][-1]}')
            decoder_path = os.path.join(config.models_dir, config.decoder_files[level])
            
            if not os.path.exists(decoder_path):
                raise FileNotFoundError(f"Decoder file not found: {decoder_path}")
            
            try:
                state = torch.load(decoder_path, map_location=config.device, weights_only=True)
                decoder.load_state_dict(state, strict=False)
            except Exception as e:
                print(f"     decoder{level.split('_')[0][-1]} ({level}) failed: {e}")
                raise
        
        self.to(config.device)
        print("   All weights loaded successfully!")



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
        print("Example: python reference_style_transfer.py content/golden_gate.jpg style/style.png outputs/ref_output.jpg 0.6")
        sys.exit(1)
    
    content_path = sys.argv[1]
    style_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "outputs/reference_output.jpg"
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
    
    config = Config()
    
    content = load_image(content_path).to(config.device)
    style = load_image(style_path).to(config.device)
    
    print("Initializing StyleTransfer model...")
    model = StyleTransfer(config).to(config.device).eval()
    
    print("Running multi-level cascaded WCT...")
    with torch.no_grad():
        output = model(content, style, alpha=alpha)
    
    save_image(output, output_path)
    print(f"\n Stylized image saved to: {output_path}")


if __name__ == "__main__":
    main()
