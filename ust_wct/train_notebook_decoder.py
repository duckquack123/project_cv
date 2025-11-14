

import os
import re
import time
from typing import List, Optional

import click
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision.transforms as T
import torchvision.datasets as dsets
from tqdm import tqdm

from .encoder import VGGEncoder
from .decoder_notebook import NotebookDecoder
from .decoder_improved import ImprovedDecoder
from .decoder_pretrained_style import PretrainedStyleDecoder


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
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, 0


def _clean_state_dict(sd: dict) -> dict:
    new = {}
    for k, v in sd.items():
        nk = re.sub(r"^module\.", "", k)
        new[nk] = v
    return new


@click.command()
@click.option("--data", "data_root", type=click.Path(exists=True), required=True,
              help="Path to training images")
@click.option("--layer", type=click.Choice(["relu1_1","relu2_1","relu3_1","relu4_1","relu5_1"]),
              default="relu4_1", show_default=True,
              help="VGG layer to train decoder for")
@click.option("--batch-size", default=8, show_default=True, help="Batch size")
@click.option("--epochs", default=1, show_default=True, help="Number of training epochs")
@click.option("--iterations", default=0, show_default=True,
              help="Number of training iterations (if >0, overrides epochs)")
@click.option("--lr", default=1e-3, show_default=True, help="Learning rate")
@click.option("--out", "out_path", type=click.Path(), required=True, help="Output checkpoint path")
@click.option("--device", default="cuda", help="Device (cuda/cpu)")
@click.option("--data-mode", type=click.Choice(["imagefolder","flat"]), default="flat",
              show_default=True, help="Dataset loader: ImageFolder or flat folder")
@click.option("--limit", type=int, default=0, show_default=True,
              help="Optional limit on number of images (0 = no limit)")
@click.option("--image-size", type=int, default=256, show_default=True,
              help="Image crop size")
@click.option("--num-workers", type=int, default=2, show_default=True, help="DataLoader workers")
@click.option("--hflip/--no-hflip", default=True, show_default=True, help="Use horizontal flip augmentation")
@click.option("--color-jitter", type=float, default=0.0, show_default=True,
              help="Color jitter strength (0 disables)")
@click.option("--random-resized-crop/--center-crop", default=True,
              show_default=True, help="Use RandomResizedCrop vs CenterCrop")
@click.option("--filelist", type=click.Path(exists=True), default=None,
              help="Optional text file with one image path per line")
@click.option("--log-interval", type=int, default=1000, show_default=True,
              help="Iterations between progress logs")
@click.option("--save-interval", type=int, default=5000, show_default=True,
              help="Iterations between checkpoints")
@click.option("--resume", "resume_checkpoint", type=click.Path(exists=True),
              default=None, help="Resume training from checkpoint")
@click.option("--pretrained-decoder", type=click.Path(exists=True), default=None,
              help="Initialize decoder from pretrained weights")
@click.option("--adaptive-loss/--no-adaptive-loss", default=False, show_default=True,
              help="Automatically adjust loss weights during training")
@click.option("--feat-loss-weight", type=float, default=1.0, show_default=True,
              help="Fixed weight for feature loss (if adaptive disabled)")
@click.option("--optimizer", type=click.Choice(["sgd","adam","adamw"]), default="adam",
              show_default=True, help="Optimizer type")
@click.option("--scheduler", type=click.Choice(["onecycle","constant","steplr"]), default="constant",
              show_default=True, help="Learning-rate scheduler type")
@click.option("--pct-start", type=float, default=0.3, show_default=True,
              help="OneCycleLR pct_start (only for onecycle)")
@click.option("--div-factor", type=float, default=25.0, show_default=True,
              help="OneCycleLR div_factor (only for onecycle)")
@click.option("--step-size", type=int, default=5, show_default=True, help="StepLR step size (epochs)")
@click.option("--step-gamma", type=float, default=0.1, show_default=True, help="StepLR gamma")
@click.option("--improved-decoder/--no-improved-decoder", default=False, show_default=True,
              help="Use improved decoder with residuals and learnable upsampling")
@click.option("--pretrained-style-decoder/--no-pretrained-style-decoder", default=False, show_default=True,
              help="Use decoder matching pretrained feature_invertor architecture")
def main(data_root, layer, batch_size, epochs, iterations, lr, out_path, device,
         data_mode, limit, image_size, num_workers, hflip, color_jitter,
         random_resized_crop, filelist, log_interval, save_interval,
         resume_checkpoint, pretrained_decoder, adaptive_loss,
         feat_loss_weight, optimizer, scheduler, pct_start, div_factor, step_size, step_gamma,
         improved_decoder, pretrained_style_decoder):

    device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    if device.type == "cuda":
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
        torch.backends.cudnn.benchmark = True

    print(f"Initializing models for layer: {layer}")
    layer_map = {'relu1_1': 'conv1_1', 'relu2_1': 'conv2_1', 'relu3_1': 'conv3_1', 
                 'relu4_1': 'conv4_1', 'relu5_1': 'conv5_1'}
    conv_layer = layer_map.get(layer, layer)
    
    enc = VGGEncoder(require_grad=False, use_pretrained_ust=True, 
                     pretrained_path=f'models/vgg_normalised_{conv_layer}.pth').to(device).eval()
    
    if pretrained_style_decoder:
        dec = PretrainedStyleDecoder(level=layer).to(device)
        print(f"  Encoder: Pretrained UST VGG (models/vgg_normalised_{conv_layer}.pth)")
        print(f"  Decoder: PRETRAINED-STYLE architecture for {layer} (matches feature_invertor)")
    elif improved_decoder:
        dec = ImprovedDecoder(level=layer).to(device)
        print(f"  Encoder: Pretrained UST VGG (models/vgg_normalised_{conv_layer}.pth)")
        print(f"  Decoder: IMPROVED architecture for {layer} (residuals + learnable upsampling)")
    else:
        dec = NotebookDecoder(level=layer).to(device)
        print(f"  Encoder: Pretrained UST VGG (models/vgg_normalised_{conv_layer}.pth)")
        print(f"  Decoder: Notebook architecture for {layer}")

    if pretrained_decoder:
        print(f"  Loading pretrained decoder from: {pretrained_decoder}")
        try:
            _ = dec.load_state_dict(_clean_state_dict(torch.load(pretrained_decoder, map_location=device)), strict=False)
            print("   Pretrained weights loaded (strict=False)")
        except Exception as e:
            print(f"   Warning: Could not load pretrained weights: {e}")
    elif resume_checkpoint:
        print(f"  Resuming from: {resume_checkpoint}")
        ckpt = torch.load(resume_checkpoint, map_location=device)
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state = ckpt['state_dict']
        else:
            state = ckpt
        state = _clean_state_dict(state)
        dec.load_state_dict(state)
        print("   Resume weights loaded")


    aug = [T.Resize(512)]
    if random_resized_crop:
        aug.append(T.RandomResizedCrop(image_size, scale=(0.7,1.0)))
    else:
        aug.append(T.CenterCrop(image_size))
    if hflip:
        aug.append(T.RandomHorizontalFlip())
    if color_jitter and color_jitter > 0:
        aug.append(T.ColorJitter(brightness=color_jitter,
                                 contrast=color_jitter,
                                 saturation=color_jitter,
                                 hue=min(0.1, color_jitter/10)))
    aug.append(T.ToTensor())
    tfm = T.Compose(aug)

    print(f"Loading dataset from: {data_root}")
    if filelist:
        with open(filelist, 'r', encoding='utf-8') as f:
            paths = [line.strip() for line in f if line.strip()]
        if limit > 0:
            paths = paths[:limit]
        ds = FileListDataset(paths, transform=tfm)
    else:
        if data_mode == "imagefolder":
            base = dsets.ImageFolder(data_root)
            files = [p for p,_ in base.samples]
            if limit>0:
                files = files[:limit]
            ds = FileListDataset(files, transform=tfm)
        else:
            ds = FlatImageDataset(data_root, transform=tfm)
            if limit>0:
                ds.files = ds.files[:limit]
    print(f"  Images: {len(ds)}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {image_size}")

    dl_kwargs = dict(
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type=="cuda"),
        drop_last=True
    )
    if num_workers > 0:
        try:
            dl_kwargs.update(persistent_workers=True, prefetch_factor=2)
        except Exception:
            pass
    dl = DataLoader(ds, **dl_kwargs)

    if iterations > 0:
        total_iterations = iterations
        use_iterations = True
        print("Training configuration:")
        print(f"  Mode: Iterations")
        print(f"  Total iterations: {total_iterations}")
    else:
        total_iterations = len(dl) * epochs
        use_iterations = False
        print("Training configuration:")
        print(f"  Mode: Epochs {0} → {epochs}")
        print(f"  Batches per epoch: {len(dl)}")
        print(f"  Total iterations: {total_iterations}")

    if optimizer == "adam":
        opt = optim.Adam(dec.parameters(), lr=lr, weight_decay=0.0)
    elif optimizer == "adamw":
        opt = optim.AdamW(dec.parameters(), lr=lr, weight_decay=1e-4)
    else:
        opt = optim.SGD(dec.parameters(), lr=lr, momentum=0.9, weight_decay=0.0)
    
    sched_obj = None
    if scheduler == "onecycle":
        sched_obj = optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                   total_steps=total_iterations,
                                                   pct_start=pct_start,
                                                   div_factor=div_factor)
    elif scheduler == "steplr":
        sched_obj = optim.lr_scheduler.StepLR(opt, step_size=max(1, step_size*len(dl)),
                                              gamma=step_gamma)
    print(f"  Optimizer: {optimizer.upper()}")
    print(f"  Initial lr: {lr}")
    print(f"  Scheduler: {sched_obj.__class__.__name__ if sched_obj else 'None (constant)'}")

    dec.train()
    dl_iter = iter(dl)
    per_pixel_losses = []
    feature_losses = []
    current_feat_weight = feat_loss_weight
    current_epoch = 0

    start_t = time.time()
    pbar = tqdm(range(total_iterations),
                desc=f"Training ({'iters' if use_iterations else f'epochs 0→{epochs}'})")

    for iteration in pbar:
        if not use_iterations:
            current_epoch = iteration // len(dl) + 1
        
        try:
            imgs, _ = next(dl_iter)
        except StopIteration:
            dl_iter = iter(dl)
            imgs, _ = next(dl_iter)
            if not use_iterations:
                print(f"\n Completed Epoch {current_epoch - 1}")

        imgs = imgs.to(device, non_blocking=True)

        with torch.no_grad():
            feats = enc(imgs)[layer]

        out = dec(feats)

        if out.shape[-2:] != imgs.shape[-2:]:
            target = F.interpolate(imgs, size=out.shape[-2:], mode='bilinear', align_corners=False)
        else:
            target = imgs

        per_pixel_loss = F.mse_loss(out, target)

        with torch.no_grad():
            out_feats = enc(out)[layer]
        feature_loss = F.mse_loss(out_feats, feats)

        if adaptive_loss:
            feat_val = feature_loss.item()
            if feat_val > 5.0:
                current_feat_weight = 2.0
            elif feat_val > 2.0:
                current_feat_weight = 1.0
            elif feat_val > 0.8:
                current_feat_weight = 0.5
            else:
                current_feat_weight = 0.25
            loss = per_pixel_loss + current_feat_weight * feature_loss
        else:
            loss = per_pixel_loss + feat_loss_weight * feature_loss

        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched_obj is not None:
            try:
                sched_obj.step()
            except:
                pass

        per_pixel_losses.append(per_pixel_loss.item())
        feature_losses.append(feature_loss.item())

        if (iteration + 1) % log_interval == 0:
            elapsed = time.time() - start_t
            n = min(log_interval, len(per_pixel_losses))
            mean_pp = sum(per_pixel_losses[-n:]) / n
            mean_feat = sum(feature_losses[-n:]) / n
            if sched_obj is not None:
                try:
                    cur_lr = sched_obj.get_last_lr()[0]
                except:
                    cur_lr = opt.param_groups[0]['lr']
            else:
                cur_lr = opt.param_groups[0]['lr']
            postfix = {
                'epoch': f'{current_epoch}/{epochs}' if not use_iterations else 'N/A',
                'pp_loss': f'{mean_pp:.6f}',
                'feat_loss': f'{mean_feat:.6f}',
                'total': f'{mean_pp + current_feat_weight * mean_feat:.6f}',
                'lr': f'{cur_lr:.6f}'
            }
            if adaptive_loss:
                postfix['f_weight'] = f'{current_feat_weight:.2f}'
            postfix['time'] = f'{elapsed:.1f}s'
            pbar.set_postfix(postfix)
            start_t = time.time()

        if (iteration + 1) % save_interval == 0:
            checkpoint_path = out_path.replace('.pth', f'_{iteration+1}.pth')
            os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
            torch.save(dec.state_dict(), checkpoint_path)
            tqdm.write(f"Saved checkpoint: {checkpoint_path}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(dec.state_dict(), out_path)
    print(f"\n Training complete! Saved final model to: {out_path}")

    nfinal = min(1000, len(per_pixel_losses))
    if nfinal > 0:
        final_pp = sum(per_pixel_losses[-nfinal:]) / nfinal
        final_feat = sum(feature_losses[-nfinal:]) / nfinal
        print("Final losses (last %d iters):" % nfinal)
        print(f"  Per-pixel loss: {final_pp:.6f}")
        print(f"  Feature loss: {final_feat:.6f}")
        print(f"  Total loss (approx): {final_pp + final_feat:.6f}")
    else:
        print("No loss statistics recorded.")

if __name__ == "__main__":
    main()
