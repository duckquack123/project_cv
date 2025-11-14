import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
import glob
import os
import re

import sys
sys.path.insert(0, '/csehome/m25csa007/m25csa007')
from ust_wct.decoder_improved import ImprovedDecoder
from ust_wct.encoder import VGGEncoder


def extract_iteration(checkpoint_path):
    match = re.search(r'_(\d+)\.pth$', checkpoint_path)
    if match:
        return int(match.group(1))
    return 0


def test_checkpoint_loss(checkpoint_path, encoder, device, test_batch):
    decoder = ImprovedDecoder(level='relu4_1').to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    decoder.load_state_dict(state_dict)
    decoder.eval()
    
    criterion = nn.MSELoss()
    
    with torch.no_grad():
        features = encoder(test_batch)
        content_features = features['relu4_1']
        
        reconstructed = decoder(content_features)
        
        recon_features_dict = encoder(reconstructed)
        recon_features = recon_features_dict['relu4_1']
        
        loss = criterion(recon_features, content_features)
    
    return loss.item()


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\nLoading pretrained UST encoder...")
    encoder = VGGEncoder(
        require_grad=False,
        use_pretrained_ust=True,
        pretrained_path='models/vgg_normalised_conv4_1.pth'
    ).to(device)
    encoder.eval()
    
    from PIL import Image
    
    content_paths = ['content/golden_gate.jpg', 'content/avril.jpg']
    style_paths = ['style/starry_night.jpg', 'style/la_muse.jpg']
    
    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(256),
        T.ToTensor()
    ])
    
    test_images = []
    for path in content_paths + style_paths:
        if os.path.exists(path):
            img = Image.open(path).convert('RGB')
            img_tensor = transform(img)
            test_images.append(img_tensor)
    
    if not test_images:
        print("No test images found!")
        return
    
    test_batch = torch.stack(test_images[:4]).to(device) if len(test_images) >= 4 else torch.stack(test_images).to(device)
    
    checkpoint_pattern = 'checkpoints/decoder_relu4_1_improved_*.pth'
    checkpoints = glob.glob(checkpoint_pattern)
    
    checkpoints = [c for c in checkpoints if 'BEST' not in c]
    checkpoints = sorted(checkpoints, key=extract_iteration)
    
    if not checkpoints:
        print(f"No checkpoints found matching pattern: {checkpoint_pattern}")
        return
    
    print(f"\nFound {len(checkpoints)} improved decoder checkpoints")
    print(f"{'Iteration':<12} {'Feature Loss':<15} {'Checkpoint'}")
    print("-" * 70)
    
    results = []
    for checkpoint_path in checkpoints:
        iteration = extract_iteration(checkpoint_path)
        checkpoint_name = os.path.basename(checkpoint_path)
        
        try:
            loss = test_checkpoint_loss(checkpoint_path, encoder, device, test_batch)
            results.append((iteration, loss, checkpoint_name))
            print(f"{iteration:<12} {loss:<15.6f} {checkpoint_name}")
        except Exception as e:
            print(f"{iteration:<12} {'ERROR':<15} {checkpoint_name} - {str(e)}")
    
    if results:
        print("\n" + "=" * 70)
        print("SUMMARY:")
        print("=" * 70)
        
        best_iteration, best_loss, best_name = min(results, key=lambda x: x[1])
        worst_iteration, worst_loss, worst_name = max(results, key=lambda x: x[1])
        
        print(f"\nBest checkpoint:  {best_name}")
        print(f"  Iteration: {best_iteration}")
        print(f"  Loss: {best_loss:.6f}")
        
        print(f"\nWorst checkpoint: {worst_name}")
        print(f"  Iteration: {worst_iteration}")
        print(f"  Loss: {worst_loss:.6f}")
        
        print(f"\nImprovement: {((worst_loss - best_loss) / worst_loss * 100):.2f}% reduction")
        
        print("\n" + "-" * 70)
        print("Loss progression (every 5 checkpoints):")
        print("-" * 70)
        for i, (iteration, loss, name) in enumerate(results):
            if i % 5 == 0 or i == len(results) - 1:
                print(f"  {iteration:>6} iters: {loss:.6f}")


if __name__ == '__main__':
    main()
