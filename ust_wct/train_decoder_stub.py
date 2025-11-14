















    




    






import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.datasets as dsets
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from typing import List

import time
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .encoder import VGGEncoder
from .decoder import SimpleDecoder


import click


class FlatImageDataset(Dataset):
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root: str, transform=None):
        self.root = root
        self.transform = transform
        self.files: List[str] = []
        for r, _, files in os.walk(root):
            for f in files:
                if os.path.splitext(f)[1].lower() in self.IMG_EXTS:
                    self.files.append(os.path.join(r, f))
        if not self.files:
            raise RuntimeError(f"No images found under {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, 0


class FileListDataset(Dataset):
    def __init__(self, files: List[str], transform=None):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, 0


@click.command()
@click.option("--data", "data_root", type=click.Path(exists=True), required=True)
@click.option("--layer", type=click.Choice(["relu1_1","relu2_1","relu3_1","relu4_1","relu5_1"]), default="relu4_1", show_default=True)
@click.option("--batch-size", default=8, show_default=True)
@click.option("--epochs", default=1, show_default=True)
@click.option("--lr", default=1e-4, show_default=True)
@click.option("--out", "out_path", type=click.Path(), required=True)
@click.option("--device", default="cuda")
@click.option("--data-mode", type=click.Choice(["imagefolder","flat"]), default="flat", show_default=True, help="Dataset loader: torchvision ImageFolder or flat recursive folder")
@click.option("--limit", type=int, default=0, show_default=True, help="Optional limit on number of images (0 = no limit)")
@click.option("--image-size", type=int, default=256, show_default=True, help="Short side resize before crop")
@click.option("--num-workers", type=int, default=2, show_default=True)
@click.option("--hflip/--no-hflip", default=True, show_default=True)
@click.option("--color-jitter", type=float, default=0.0, show_default=True, help="Color jitter strength (0 disables)")
@click.option("--random-resized-crop/--center-crop", default=True, show_default=True, help="Use RandomResizedCrop vs CenterCrop")
@click.option("--filelist", type=click.Path(exists=True), default=None, help="Optional text file with one image path per line (overrides data root scan)")
@click.option("--log-interval", type=int, default=100, show_default=True, help="Batches between progress logs")
@click.option("--resume", "resume_checkpoint", type=click.Path(exists=True), default=None, help="Resume training from checkpoint")
@click.option("--start-epoch", type=int, default=0, show_default=True, help="Starting epoch (used with --resume)")
def main(data_root, layer, batch_size, epochs, lr, out_path, device, data_mode, limit, image_size, num_workers, hflip, color_jitter, random_resized_crop, filelist, log_interval, resume_checkpoint, start_epoch):
    device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    layer_map = {'relu1_1': 'conv1_1', 'relu2_1': 'conv2_1', 'relu3_1': 'conv3_1', 
                 'relu4_1': 'conv4_1', 'relu5_1': 'conv5_1'}
    conv_layer = layer_map.get(layer, layer)
    pretrained_path = f'models/vgg_normalised_{conv_layer}.pth'
    
    print(f"Loading pretrained UST encoder: {pretrained_path}")
    enc = VGGEncoder(require_grad=False, use_pretrained_ust=True, 
                     pretrained_path=pretrained_path).to(device).eval()
    print("   Loaded pretrained UST VGG encoder")
    
    layer_channels = {"relu1_1":64, "relu2_1":128, "relu3_1":256, "relu4_1":512, "relu5_1":512}

    in_ch = layer_channels[layer]
    num_upsamples = 0
    if in_ch >= 512:
        num_upsamples = 3  
    elif in_ch >= 256:
        num_upsamples = 2
    elif in_ch >= 128:
        num_upsamples = 1
    dec = SimpleDecoder(in_channels=in_ch, num_upsamples=num_upsamples).to(device)
    
    if resume_checkpoint:
        print(f"Resuming from checkpoint: {resume_checkpoint}")
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            dec.load_state_dict(checkpoint['state_dict'])
        else:
            dec.load_state_dict(checkpoint)

    aug: list = [T.Resize(image_size)]
    if random_resized_crop:
        aug.append(T.RandomResizedCrop(image_size, scale=(0.7, 1.0)))
    else:
        aug.append(T.CenterCrop(image_size))
    if hflip:
        aug.append(T.RandomHorizontalFlip())
    if color_jitter and color_jitter > 0:
        aug.append(T.ColorJitter(brightness=color_jitter, contrast=color_jitter, saturation=color_jitter, hue=min(0.1, color_jitter/10)))
    aug.append(T.ToTensor())
    tfm = T.Compose(aug)

    if filelist:
        with open(filelist, 'r', encoding='utf-8') as f:
            paths = [line.strip() for line in f if line.strip()]
        if limit > 0:
            paths = paths[:limit]
        ds = FileListDataset(paths, transform=tfm)
    else:
        if data_mode == "imagefolder":
            base = dsets.ImageFolder(data_root)
            files = [p for p, _ in base.samples]
            if limit > 0:
                files = files[:limit]
            ds = FileListDataset(files, transform=tfm)
        else:
            ds = FlatImageDataset(data_root, transform=tfm)
            if limit > 0:
                ds.files = ds.files[:limit]

    print(f"Dataset: {data_root} (mode={data_mode})")
    print(f"Images: {len(ds)} | Batch size: {batch_size} | Workers: {num_workers} | Image size: {image_size}")

    dl_kwargs = dict(batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    if num_workers and num_workers > 0:
        dl_kwargs.update(persistent_workers=True, prefetch_factor=2)
    dl = DataLoader(ds, **dl_kwargs)
    
    opt = optim.Adam(dec.parameters(), lr=lr)

    pixel_loss_fn = nn.MSELoss().to(device)
    feature_loss_fn = nn.MSELoss().to(device)
    
    feature_weight = 1.0 
    pixel_weight = 1.0 

    print(f"\nTraining {layer} decoder:")
    print(f"  Total epochs: {start_epoch} → {start_epoch + epochs}")
    print(f"  Learning rate: {lr}")
    print(f"  Output checkpoint: {out_path}\n")

    print("Running calibration for loss balancing...")
    num_calibration_batches = 100 
    total_pixel_loss = 0.0
    total_feat_loss = 0.0
    batches_run = 0

    dec.eval() 
    with torch.no_grad():
        for i, (imgs, _) in enumerate(tqdm(dl, desc="Calibrating", total=num_calibration_batches)):
            if i >= num_calibration_batches:
                break
            
            imgs = imgs.to(device, non_blocking=True)
            
            feats, _ = enc.encode_to(imgs, layer)
            out = dec(feats)

            if out.shape[-2:] != imgs.shape[-2:]:
                target_imgs = F.interpolate(imgs, size=out.shape[-2:], mode='bilinear', align_corners=False)
            else:
                target_imgs = imgs

            loss_pixel = pixel_loss_fn(out, target_imgs)
            
            feats_out, _ = enc.encode_to(out, layer) 
            feats_target, _ = enc.encode_to(target_imgs, layer)
            loss_feat = feature_loss_fn(feats_out, feats_target)

            total_pixel_loss += loss_pixel.item()
            total_feat_loss += loss_feat.item()
            batches_run += 1

    avg_pixel_loss = total_pixel_loss / max(batches_run, 1)
    avg_feat_loss = total_feat_loss / max(batches_run, 1)

    pixel_weight = avg_feat_loss / (avg_pixel_loss + 1e-8) 

    pixel_weight = 1.0

    print(f"Calibration complete:")
    print(f"  Avg Pixel Loss: {avg_pixel_loss:.6f}")
    print(f"  Avg Feature Loss: {avg_feat_loss:.6f}")
    print(f"  Setting 'pixel_weight' to: {pixel_weight:.2f}")
    print("--- Starting main training ---")

    for epoch in range(start_epoch, start_epoch + epochs):
        dec.train()
        total = 0.0
        start_t = time.time()
        pbar = tqdm(enumerate(dl, 1), total=len(dl), desc=f"Epoch {epoch+1}/{start_epoch + epochs}")
        for i, (imgs, _) in pbar:
            imgs = imgs.to(device, non_blocking=True)

            with torch.no_grad():
                feats, _ = enc.encode_to(imgs, layer)
            
            out = dec(feats)

            if out.shape[-2:] != imgs.shape[-2:]:
                target_imgs = F.interpolate(imgs, size=out.shape[-2:], mode='bilinear', align_corners=False)
            else:
                target_imgs = imgs
            
            loss_pixel = pixel_loss_fn(out, target_imgs)

            feats_out, _ = enc.encode_to(out, layer) 

            with torch.no_grad():
                feats_target, _ = enc.encode_to(target_imgs, layer)
            
            loss_feat = feature_loss_fn(feats_out, feats_target)

            loss = (pixel_weight * loss_pixel) + (feature_weight * loss_feat)
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * imgs.size(0)
            if (i % log_interval == 0) or (i == len(dl)):
                elapsed = time.time() - start_t
                seen = i * imgs.size(0)
                ips = seen / max(elapsed, 1e-6)
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "avg": f"{total/seen:.4f}", "img/s": f"{ips:.1f}"})
        
        avg = total / len(ds)
        print(f"Epoch {epoch+1}/{start_epoch + epochs} - recon loss: {avg:.4f}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(dec.state_dict(), out_path)
    print(f"Saved decoder to {out_path}")


if __name__ == "__main__":
    main()