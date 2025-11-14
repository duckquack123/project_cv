import torch


def wct_transform(content_feat, style_feat, alpha=1.0, eps=1e-5):
    if content_feat.dim() == 4:
        content_feat = content_feat.squeeze(0)
    if style_feat.dim() == 4:
        style_feat = style_feat.squeeze(0)
    
    C, H, W = content_feat.size()
    
    content_feat = content_feat.double()
    style_feat = style_feat.double()
    
    content_flat = content_feat.view(C, -1)
    style_flat = style_feat.view(C, -1)
    
    content_mean = torch.mean(content_flat, dim=1, keepdim=True)
    content_centered = content_flat - content_mean
    
    content_cov = torch.mm(content_centered, content_centered.t()) / (H * W - 1)
    
    content_eig_val, content_eig_vec = torch.linalg.eigh(content_cov)
    content_eig_val = torch.flip(content_eig_val, [0])
    content_eig_vec = torch.flip(content_eig_vec, [1])
    
    k_c = C
    for i in range(C):
        if content_eig_val[i] < eps:
            k_c = i
            break
    
    D_c_inv_sqrt = torch.diag(content_eig_val[0:k_c].pow(-0.5))
    whitening_matrix = torch.mm(
        torch.mm(content_eig_vec[:, 0:k_c], D_c_inv_sqrt),
        content_eig_vec[:, 0:k_c].t()
    )
    
    whitened = torch.mm(whitening_matrix, content_centered)
    
    style_mean = torch.mean(style_flat, dim=1, keepdim=True)
    style_centered = style_flat - style_mean
    
    style_H, style_W = style_feat.size(1), style_feat.size(2)
    style_cov = torch.mm(style_centered, style_centered.t()) / (style_H * style_W - 1)
    
    style_eig_val, style_eig_vec = torch.linalg.eigh(style_cov)
    
    k_s = C
    for i in range(C):
        if style_eig_val[i] < eps:
            k_s = i
            break
    
    D_s_sqrt = torch.diag(style_eig_val[k_s:].pow(0.5))
    coloring_matrix = torch.mm(
        torch.mm(style_eig_vec[:, k_s:], D_s_sqrt),
        style_eig_vec[:, k_s:].t()
    )
    
    colored = torch.mm(coloring_matrix, whitened)
    
    styled_feat = colored + style_mean
    
    blended = alpha * styled_feat + (1.0 - alpha) * content_flat
    
    output = blended.view(C, H, W)
    
    return output.float()


def wct(f_c: torch.Tensor, f_s: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    squeeze_output = False
    if f_c.dim() == 3:
        f_c = f_c.unsqueeze(0)
        squeeze_output = True
    if f_s.dim() == 3:
        f_s = f_s.unsqueeze(0)
    
    B = f_c.size(0)
    results = []
    
    for i in range(B):
        content_single = f_c[i]
        style_single = f_s[i] if i < f_s.size(0) else f_s[0]
        
        transformed = wct_transform(content_single, style_single, alpha)
        results.append(transformed)
    
    output = torch.stack(results, dim=0)
    
    if squeeze_output:
        output = output.squeeze(0)
    
    return output
