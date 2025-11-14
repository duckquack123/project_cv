import torch


def wct_transform(content_feat, style_feat, alpha=1.0, eps=1e-5):
    if content_feat.dim() == 4:
        content_feat = content_feat.squeeze(0)
    if style_feat.dim() == 4:
        style_feat = style_feat.squeeze(0)
    
    content_feat = content_feat.double()
    style_feat = style_feat.double()
    
    c_channels, c_width, c_height = content_feat.size(0), content_feat.size(1), content_feat.size(2)
    cfv = content_feat.view(c_channels, -1)
    
    c_mean = torch.mean(cfv, 1, keepdim=True)
    cfv = cfv - c_mean
    
    c_covm = torch.mm(cfv, cfv.t()).div((c_width * c_height) - 1)
    c_u, c_e, c_v = torch.svd(c_covm, some=False)
    
    k_c = c_channels
    for i in range(c_channels):
        if c_e[i] < eps:
            k_c = i
            break
    
    c_d = (c_e[0:k_c]).pow(-0.5)
    w_step1 = torch.mm(c_v[:, 0:k_c], torch.diag(c_d))
    w_step2 = torch.mm(w_step1, (c_v[:, 0:k_c].t()))
    whitened = torch.mm(w_step2, cfv)
    
    style_feat = style_feat.double()
    _, s_width, s_height = style_feat.size(0), style_feat.size(1), style_feat.size(2)
    sfv = style_feat.view(c_channels, -1)
    
    s_mean = torch.mean(sfv, 1, keepdim=True)
    sfv = sfv - s_mean
    
    s_covm = torch.mm(sfv, sfv.t()).div((s_width * s_height) - 1)
    s_u, s_e, s_v = torch.linalg.svd(s_covm, full_matrices=False)

    
    s_k = c_channels
    for i in range(c_channels):
        if s_e[i] < eps:
            s_k = i
            break
    
    s_d = (s_e[0:s_k]).pow(0.5)
    c_step1 = torch.mm(s_v[:, 0:s_k], torch.diag(s_d))
    c_step2 = torch.mm(c_step1, s_v[:, 0:s_k].t())
    colored = torch.mm(c_step2, whitened)
    
    cs_features = colored + s_mean
    cs_features = cs_features.view_as(content_feat)
    
    ccsf = alpha * cs_features + (1.0 - alpha) * content_feat
    
    whitened_feat = whitened.view_as(content_feat).float()
    
    return ccsf.float(), whitened_feat


def wct(f_c: torch.Tensor, f_s: torch.Tensor, alpha: float = 1.0, return_whitened: bool = False) -> torch.Tensor:
    squeeze_output = False
    if f_c.dim() == 3:
        f_c = f_c.unsqueeze(0)
        squeeze_output = True
    if f_s.dim() == 3:
        f_s = f_s.unsqueeze(0)
    
    B = f_c.size(0)
    results = []
    whitened_results = []
    for i in range(B):
        content_single = f_c[i]
        style_single = f_s[i] if i < f_s.size(0) else f_s[0]
        transformed, whitened = wct_transform(content_single, style_single, alpha)
        results.append(transformed)
        whitened_results.append(whitened)
    
    output = torch.stack(results, dim=0)
    whitened_output = torch.stack(whitened_results, dim=0)
    
    if squeeze_output:
        output = output.squeeze(0)
        whitened_output = whitened_output.squeeze(0)
    
    if return_whitened:
        return output, whitened_output
    return output


def compute_covariance_stats(f_c, f_s, f_t, f_whitened):
    f_c = f_c.squeeze(0).double()
    f_s = f_s.squeeze(0).double()
    f_t = f_t.squeeze(0).double()
    f_whitened = f_whitened.squeeze(0).double()
    
    C = f_c.size(0)
    
    cfv = f_c.view(C, -1)
    c_mean = cfv.mean(1, keepdim=True)
    cfv_centered = cfv - c_mean
    c_cov = torch.mm(cfv_centered, cfv_centered.t()) / (cfv.size(1) - 1)
    c_eig = torch.linalg.eigvalsh(c_cov)
    
    sfv = f_s.view(C, -1)
    s_mean = sfv.mean(1, keepdim=True)
    sfv_centered = sfv - s_mean
    s_cov = torch.mm(sfv_centered, sfv_centered.t()) / (sfv.size(1) - 1)
    s_eig = torch.linalg.eigvalsh(s_cov)
    
    wfv = f_whitened.view(C, -1)
    w_mean = wfv.mean(1, keepdim=True)
    wfv_centered = wfv - w_mean
    w_cov = torch.mm(wfv_centered, wfv_centered.t()) / (wfv.size(1) - 1)
    w_eig = torch.linalg.eigvalsh(w_cov)
    
    tfv = f_t.view(C, -1)
    t_mean = tfv.mean(1, keepdim=True)
    tfv_centered = tfv - t_mean
    t_cov = torch.mm(tfv_centered, tfv_centered.t()) / (tfv.size(1) - 1)
    t_eig = torch.linalg.eigvalsh(t_cov)
    
    c_stats = {
        'eig_min': c_eig.min().item(),
        'eig_max': c_eig.max().item(),
        'trace': c_eig.sum().item(),
        'condition': (c_eig.max() / (c_eig.min() + 1e-10)).item(),
        'whitened_eig_min': w_eig.min().item(),
        'whitened_eig_max': w_eig.max().item(),
    }
    
    s_stats = {
        'eig_min': s_eig.min().item(),
        'eig_max': s_eig.max().item(),
        'trace': s_eig.sum().item(),
        'condition': (s_eig.max() / (s_eig.min() + 1e-10)).item(),
    }
    
    t_stats = {
        'eig_min': t_eig.min().item(),
        'eig_max': t_eig.max().item(),
        'trace': t_eig.sum().item(),
        'condition': (t_eig.max() / (t_eig.min() + 1e-10)).item(),
    }
    
    return c_stats, s_stats, t_stats
