import torch
import torch.nn.functional as F


def _batch_covariance(x: torch.Tensor, eps: float = 1e-5):
    B, C, H, W = x.shape
    f = x.view(B, C, -1)
    mean = f.mean(dim=2, keepdim=True)
    f_centered = f - mean
    cov = f_centered.bmm(f_centered.transpose(1, 2)) / (H * W - 1 + eps)
    return mean.squeeze(2), cov


def _whiten(f: torch.Tensor, eps: float = 1e-5):
    B, C, H, W = f.shape
    
    mean, cov = _batch_covariance(f, eps)
    f_flat = f.view(B, C, -1)

    whitened = []
    for b in range(B):
        c = cov[b] + eps * torch.eye(C, device=f.device, dtype=f.dtype)
        
        S, U = torch.linalg.eigh(c)
        
        S = torch.clamp(S, min=eps)
        
        D_inv_sqrt = torch.diag(S.rsqrt())
        
        Wm = U @ D_inv_sqrt @ U.t()
        
        fc = f_flat[b] - mean[b].unsqueeze(1)
        fw = Wm @ fc
        
        whitened.append(fw)
        
    fw = torch.stack(whitened, dim=0).view(B, C, H, W)
    return fw, mean


def _color(fw: torch.Tensor, style: torch.Tensor, eps: float = 1e-5):
    B, C, H, W = fw.shape
    
    mean_s, cov_s = _batch_covariance(style, eps)
    
    colored = []
    for b in range(B):
        cs = cov_s[b] + eps * torch.eye(C, device=fw.device, dtype=fw.dtype)
        
        S_s, U_s = torch.linalg.eigh(cs)
        
        S_s = torch.clamp(S_s, min=eps)
        
        D_s_sqrt = torch.diag(S_s.sqrt())
        
        Cm = U_s @ D_s_sqrt @ U_s.t()
        
        fw_flat = fw[b].view(C, -1)
        fc = Cm @ fw_flat
        
        colored.append(fc)
        
    fc = torch.stack(colored, dim=0).view(B, C, H, W)
    
    return fc, mean_s


def wct(f_c: torch.Tensor, f_s: torch.Tensor, alpha: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    
    B, C, H_c, W_c = f_c.shape
    _B, _C, H_s, W_s = f_s.shape
    
    assert C == _C, "Content and style feature channels must match"

    fw, mc = _whiten(f_c, eps)

    ft_zero_mean, ms = _color(fw, f_s, eps)
    
    f_c_zero_mean = f_c.view(B, C, -1) - mc.unsqueeze(2)
    f_c_zero_mean = f_c_zero_mean.view(B, C, H_c, W_c)

    
    if f_c_zero_mean.shape[2:] != ft_zero_mean.shape[2:]:
        ft_zero_mean = F.interpolate(ft_zero_mean, size=f_c_zero_mean.shape[2:], mode='bilinear', align_corners=False)

    blended_features = alpha * ft_zero_mean + (1 - alpha) * f_c_zero_mean
    
    final_features = blended_features + ms.view(B, C, 1, 1)
    
    return final_features