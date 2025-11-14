import torch
from PIL import Image
import torchvision.transforms as T
import sys
import os

from ust_wct.encoder import VGGEncoder
from ust_wct.decoder_improved import ImprovedDecoder
from ust_wct.decoder_pretrained_style import PretrainedStyleDecoder
from ust_wct.decoder_notebook import NotebookDecoder


def test_reconstruction(content_path='content/golden_gate.jpg', 
                       checkpoint_path='checkpoints/decoder_relu4_1_improved_BEST.pth',
                       decoder_type='auto'):
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    encoder = VGGEncoder(
        require_grad=False,
        use_pretrained_ust=True,
        pretrained_path='models/vgg_normalised_conv4_1.pth'
    ).to(device).eval()
    
    if decoder_type == 'auto':
        if 'pretrained_style' in checkpoint_path:
            decoder_type = 'pretrained_style'
        elif 'improved' in checkpoint_path:
            decoder_type = 'improved'
        else:
            decoder_type = 'notebook'
    
    print(f"Loading {decoder_type} decoder...")
    if decoder_type == 'pretrained_style':
        decoder = PretrainedStyleDecoder(level='relu4_1').to(device)
    elif decoder_type == 'improved':
        decoder = ImprovedDecoder(level='relu4_1').to(device)
    else:
        decoder = NotebookDecoder(level='relu4_1').to(device)
    
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
    decoder.load_state_dict(state_dict)
    decoder.eval()
    
    if not os.path.exists(content_path):
        print(f"ERROR: Image not found: {content_path}")
        return
    
    print(f"Loading image: {content_path}")
    img = Image.open(content_path).convert('RGB')
    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(256),
        T.ToTensor()
    ])
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    print("Running reconstruction test...")
    with torch.no_grad():
        features = encoder(img_tensor)
        content_features = features['relu4_1']
        
        reconstructed = decoder(content_features)
        
        mse = torch.nn.functional.mse_loss(reconstructed, img_tensor)
        print(f"  Reconstruction MSE: {mse.item():.6f}")
        
        recon_features = encoder(reconstructed)['relu4_1']
        feature_loss = torch.nn.functional.mse_loss(recon_features, content_features)
        print(f"  Feature loss (encoder space): {feature_loss.item():.6f}")
    
    output_path = f'outputs/test_reconstruction_{os.path.basename(checkpoint_path).replace(".pth", ".jpg")}'
    os.makedirs('outputs', exist_ok=True)
    
    recon_img = reconstructed.squeeze(0).clamp(0, 1)
    recon_pil = T.ToPILImage()(recon_img.cpu())
    recon_pil.save(output_path)
    print(f"\n Reconstruction saved to: {output_path}")
    
    import numpy as np
    arr = np.array(recon_pil)
    print(f"\nOutput image statistics:")
    print(f"  Std: {arr.std():.2f}")
    
   

if __name__ == '__main__':
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
        content = sys.argv[2] if len(sys.argv) > 2 else 'content/golden_gate.jpg'
        decoder_type = sys.argv[3] if len(sys.argv) > 3 else 'auto'
        test_reconstruction(content, checkpoint, decoder_type)
    else:
        test_reconstruction()
