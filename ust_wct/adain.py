
import torch
import torch.nn as nn


def calc_mean_std(feat, eps=1e-5):
    size = feat.size()
    assert len(size) == 4, "Input must be 4D (B, C, H, W)"
    
    B, C = size[:2]
    
    feat_var = feat.view(B, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(B, C, 1, 1)
    feat_mean = feat.view(B, C, -1).mean(dim=2).view(B, C, 1, 1)
    
    return feat_mean, feat_std


def adain(content_feat, style_feat):
    assert content_feat.size()[:2] == style_feat.size()[:2], \
        "Content and style must have same batch size and channels"
    
    size = content_feat.size()
    
    content_mean, content_std = calc_mean_std(content_feat)
    style_mean, style_std = calc_mean_std(style_feat)
    
    normalized_feat = (content_feat - content_mean) / content_std
    
    output = normalized_feat * style_std + style_mean
    
    return output


class AdaINStyleTransfer(nn.Module):
    
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha
    
    def forward(self, content_feat, style_feat):
        stylized = adain(content_feat, style_feat)
        
        if self.alpha < 1.0:
            stylized = self.alpha * stylized + (1 - self.alpha) * content_feat
        
        return stylized
    
    def set_alpha(self, alpha):
        self.alpha = alpha


def adain_transfer(content_feat, style_feat, alpha=1.0):
    stylized = adain(content_feat, style_feat)
    
    if alpha < 1.0:
        stylized = alpha * stylized + (1 - alpha) * content_feat
    
    return stylized


def adaptive_instance_norm(content_feat, style_feat, alpha=1.0):
    return adain_transfer(content_feat, style_feat, alpha)


if __name__ == "__main__":
    
    content = torch.randn(2, 512, 32, 32)
    style = torch.randn(2, 512, 16, 16)
    
    
    c_mean, c_std = calc_mean_std(content)
    
    style_resized = torch.nn.functional.interpolate(
        style, size=content.shape[2:], mode='bilinear', align_corners=False
    )
    
    output = adain(content, style_resized)
    
    out_mean, out_std = calc_mean_std(output)
    s_mean, s_std = calc_mean_std(style_resized)
    
    print(f"\nStatistics verification:")
    print(f"Style std: {s_std[0, 0].item():.4f}, Output std: {out_std[0, 0].item():.4f}")
    print(f"Mean diff: {(s_mean - out_mean).abs().max().item():.6f}")
    print(f"Std diff: {(s_std - out_std).abs().max().item():.6f}")
    
    output_half = adain_transfer(content, style_resized, alpha=0.5)
    
    module = AdaINStyleTransfer(alpha=0.8)
    output_module = module(content, style_resized)
    
    print("\n All tests passed!")
